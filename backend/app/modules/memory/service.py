import json
import logging
from typing import Any

from ..llm_providers.base import ProviderFailure, string_list, strip_json_fences
from ..llm_providers.orchestrator import generate_text

logger = logging.getLogger(__name__)
MEMORY_TYPES = frozenset({"episodic", "semantic", "task", "entity", "contextual"})
_MEMORY_TYPE_ALIASES = {
    "fact": "semantic",
    "facts": "semantic",
    "knowledge": "semantic",
    "concept": "semantic",
    "decision": "semantic",
    "decisions": "semantic",
    "note": "semantic",
    "summary": "episodic",
    "event": "episodic",
    "meeting": "episodic",
    "interview": "episodic",
    "conversation": "episodic",
    "action": "task",
    "action_item": "task",
    "todo": "task",
    "reminder": "task",
    "person": "entity",
    "people": "entity",
    "organization": "entity",
    "context": "contextual",
    "background": "contextual",
}


def _normalize_memory_type(raw_type: Any) -> str:
    if not isinstance(raw_type, str) or not raw_type.strip():
        return "episodic"
    cleaned = raw_type.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in MEMORY_TYPES:
        return cleaned
    return _MEMORY_TYPE_ALIASES.get(cleaned, "episodic")
CHUNK_CHAR_LIMIT = 5_000
CHUNK_OVERLAP_SEGMENTS = 2
CHUNK_OVERLAP_CHARS = 600


TEMPLATE_INSTRUCTIONS = {
    "executive": "Produce a concise executive summary highlighting strategic takeaways, key decisions, and clear owners.",
    "one_on_one": "Focus on feedback, blockers, coaching notes, career/goal updates, and mutual commitments.",
    "sales": "Highlight customer pain points, budget/timeline signals, objections, next steps, and stakeholders.",
    "standup": "Summarize progress since last sync, planned work, and blockers clearly.",
    "lecture": "Summarize core concepts, definitions, key examples, and study takeaways.",
}


def _format_segment_line(
    segment: dict[str, Any],
    index: int,
    speaker_names: dict[str, str] | None = None,
) -> tuple[str, str] | None:
    if not isinstance(segment, dict):
        return None
    segment_id = str(segment.get("segment_id", index))
    text = segment.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        start_time = max(0.0, float(segment["start_time"]))
        end_time = max(start_time, float(segment["end_time"]))
    except (KeyError, TypeError, ValueError):
        return None
    raw_speaker = segment.get("speaker_id")
    speaker_part = ""
    if isinstance(raw_speaker, str) and raw_speaker.strip():
        resolved_speaker = (speaker_names or {}).get(raw_speaker.strip(), raw_speaker.strip())
        speaker_part = f" {resolved_speaker}"
    formatted = f"[{segment_id}{speaker_part} {start_time:.1f}-{end_time:.1f}] {text.strip()}"
    return segment_id, formatted


def _chunk_formatted_segments(formatted_items: list[tuple[str, str]]) -> list[tuple[str, set[str]]]:
    if not formatted_items:
        return []
    chunks: list[tuple[str, set[str]]] = []
    start_idx = 0
    total = len(formatted_items)
    while start_idx < total:
        chunk_lines: list[str] = []
        chunk_ids: set[str] = set()
        chars = 0
        idx = start_idx
        while idx < total:
            seg_id, line = formatted_items[idx]
            added = len(line) + (1 if chunk_lines else 0)
            if chunk_lines and chars + added > CHUNK_CHAR_LIMIT:
                break
            chunk_lines.append(line)
            chunk_ids.add(seg_id)
            chars += added
            idx += 1
        chunks.append(("\n".join(chunk_lines), chunk_ids))
        if idx >= total:
            break
        start_idx = max(start_idx + 1, idx - CHUNK_OVERLAP_SEGMENTS)
    return chunks


def _chunk_plain_text(transcript: str) -> list[tuple[str, set[str]]]:
    cleaned = transcript.strip()
    if not cleaned:
        return [("", set())]
    chunks: list[tuple[str, set[str]]] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(length, start + CHUNK_CHAR_LIMIT)
        if end < length:
            split_at = cleaned.rfind("\n", start + CHUNK_CHAR_LIMIT // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + CHUNK_CHAR_LIMIT // 2, end)
            if split_at > start:
                end = split_at
        chunks.append((cleaned[start:end].strip(), set()))
        if end >= length:
            break
        start = max(start + 1, end - CHUNK_OVERLAP_CHARS)
    return chunks


def _extract_chunk(
    source_text: str,
    segment_ids: set[str],
    provider: str | None,
    model: str | None,
    template: str,
    speaker_context: str = "",
) -> tuple[dict[str, Any], dict[str, str]]:
    template_hint = TEMPLATE_INSTRUCTIONS.get(template, TEMPLATE_INSTRUCTIONS["executive"])
    system = (
        "Extract only information explicitly supported by the transcript. "
        f"{template_hint} "
        "STRICT SPEAKER ATTRIBUTION: Pay close attention to the speaker tag on every line (e.g. [id speaker_1 ...], [id speaker_2 ...]). "
        "Determine WHO each speaker_id is strictly from what that speaker_id says (e.g. 'I am <Name>') and who they address (e.g. 'Hi, <OtherName>'). "
        "Every fact, background detail, project, question, or answer MUST be attributed only to the speaker_id whose lines actually state it — "
        "never attribute a candidate's education/projects/answers to the interviewer or vice versa. "
        "If a Known Speakers mapping is provided, apply those exact speaker names/roles consistently instead of generic labels. "
        "If the transcript is in a non-English or mixed language (such as Marathi or Hindi/Hinglish), write clear "
        "English titles, summaries, topics, entities, decisions, and action items while preserving key original "
        "names or domain terms so cross-language search works accurately. "
        "Break distinct facts, decisions, commitments, and topics into focused, self-contained memories "
        "with concrete names, dates, numbers, and owners when stated. "
        "Return ONLY valid JSON with keys summary, memories, and optional speaker_map (object mapping speaker_id to identified name/role, e.g. {\"speaker_1\": \"Alice (Interviewer)\"}). "
        "Each memory has title, content, summary "
        "(1 concise sentence for that memory), memory_type (episodic, semantic, task, entity, contextual), "
        "topics, entities, decisions, action_items, and source_segment_ids. source_segment_ids must contain only "
        "the provided segment_id values that directly support the memory. Use empty arrays when absent. Do not invent details."
    )
    user_content = f"{speaker_context}\n\n{source_text}" if speaker_context else source_text
    parsed: Any = None
    for json_attempt in range(2):
        prompt_text = (
            user_content
            if json_attempt == 0
            else f"{user_content}\n\nIMPORTANT: Your previous output was invalid JSON. Output ONLY a single valid JSON object with no markdown fences or extra text."
        )
        response = generate_text(
            [{"role": "user", "content": prompt_text}],
            system=system,
            provider=provider,
            model=model,
        )
        try:
            parsed = json.loads(strip_json_fences(response))
            break
        except json.JSONDecodeError as error:
            if json_attempt == 1:
                logger.warning("Memory extraction returned invalid JSON.")
                raise ProviderFailure("MEMORY_EXTRACTION_FAILED", "The AI provider returned invalid structured memory data.") from error
    if not isinstance(parsed, dict):
        raise ProviderFailure("MEMORY_EXTRACTION_FAILED", "The AI provider returned an invalid structured memory object.")
    memories = parsed.get("memories")
    if not isinstance(memories, list) or not isinstance(parsed.get("summary"), str):
        raise ProviderFailure("MEMORY_EXTRACTION_FAILED", "The AI provider response did not match the expected memory schema.")
    validated: list[dict[str, Any]] = []
    for item in memories:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("title"), str)
            or not item["title"].strip()
            or not isinstance(item.get("content"), str)
            or not item["content"].strip()
        ):
            raise ProviderFailure("MEMORY_EXTRACTION_FAILED", "A generated memory was missing its title or content.")
        memory_type = _normalize_memory_type(item.get("memory_type", "episodic"))
        source_segment_ids = string_list(item.get("source_segment_ids"))
        if any(segment_id not in segment_ids for segment_id in source_segment_ids):
            raise ProviderFailure("MEMORY_EXTRACTION_FAILED", "A generated memory cited an unknown transcript segment.")
        item_summary = item.get("summary")
        validated.append(
            {
                "title": item["title"].strip()[:250],
                "content": item["content"].strip(),
                "summary": item_summary.strip()[:500] if isinstance(item_summary, str) and item_summary.strip() else "",
                "memory_type": memory_type,
                "topics": string_list(item.get("topics")),
                "entities": string_list(item.get("entities")),
                "decisions": string_list(item.get("decisions")),
                "action_items": string_list(item.get("action_items")),
                "source_segment_ids": source_segment_ids,
            }
        )
    speaker_map: dict[str, str] = {}
    if isinstance(parsed.get("speaker_map"), dict):
        for k, v in parsed["speaker_map"].items():
            if isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip():
                speaker_map[k.strip()] = v.strip()[:120]
    return {"summary": parsed["summary"].strip(), "memories": validated}, speaker_map


def _merge_list_unique(left: list[str], right: list[str], limit: int = 30) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for val in [*left, *right]:
        key = val.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(val.strip())
            if len(merged) >= limit:
                break
    return merged


def _merge_extracted_chunks(chunk_results: list[dict[str, Any]]) -> dict[str, Any]:
    if len(chunk_results) == 1:
        return chunk_results[0]
    summaries: list[str] = []
    merged_memories: list[dict[str, Any]] = []
    by_key: dict[str, int] = {}
    for result in chunk_results:
        summary = result.get("summary", "").strip()
        if summary and summary not in summaries:
            summaries.append(summary)
        for mem in result.get("memories", []):
            title_key = " ".join(mem["title"].lower().split())
            existing_idx = by_key.get(title_key)
            if existing_idx is not None:
                existing = merged_memories[existing_idx]
                if len(mem["content"]) > len(existing["content"]):
                    existing["content"] = mem["content"]
                if mem.get("summary") and len(mem["summary"]) > len(existing.get("summary", "")):
                    existing["summary"] = mem["summary"]
                existing["topics"] = _merge_list_unique(existing["topics"], mem["topics"])
                existing["entities"] = _merge_list_unique(existing["entities"], mem["entities"])
                existing["decisions"] = _merge_list_unique(existing["decisions"], mem["decisions"])
                existing["action_items"] = _merge_list_unique(existing["action_items"], mem["action_items"])
                existing["source_segment_ids"] = _merge_list_unique(
                    existing["source_segment_ids"], mem["source_segment_ids"], limit=50
                )
            else:
                by_key[title_key] = len(merged_memories)
                merged_memories.append(dict(mem))
    combined_summary = " ".join(summaries).strip()
    return {"summary": combined_summary, "memories": merged_memories}


def extract_memories(
    transcript: str,
    provider: str | None = None,
    model: str | None = None,
    source_segments: list[dict[str, Any]] | None = None,
    template: str = "executive",
    speaker_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    formatted_items: list[tuple[str, str]] = []
    if source_segments:
        for index, segment in enumerate(source_segments):
            formatted = _format_segment_line(segment, index, speaker_names=speaker_names)
            if formatted is not None:
                formatted_items.append(formatted)
    if formatted_items:
        chunks = _chunk_formatted_segments(formatted_items)
    else:
        chunks = _chunk_plain_text(transcript)

    chunk_results: list[dict[str, Any]] = []
    known_speakers: dict[str, str] = {}
    first_summary = ""
    for index, (chunk_text, chunk_segment_ids) in enumerate(chunks):
        context_parts: list[str] = []
        if index > 0 and known_speakers:
            context_parts.append(f"Known Speakers from earlier turns: {json.dumps(known_speakers, ensure_ascii=False)}")
        elif index > 0 and first_summary:
            context_parts.append(f"Earlier transcript context: {first_summary[:400]}")
        result, chunk_speakers = _extract_chunk(
            chunk_text,
            chunk_segment_ids,
            provider=provider,
            model=model,
            template=template,
            speaker_context="\n".join(context_parts),
        )
        chunk_results.append(result)
        if not first_summary and result.get("summary"):
            first_summary = result["summary"]
        for k, v in chunk_speakers.items():
            known_speakers.setdefault(k, v)
    return _merge_extracted_chunks(chunk_results)


def build_deterministic_mom(
    title: str,
    date_label: str,
    transcript: str,
    source_segments: list[dict[str, Any]] | None = None,
    speaker_names: dict[str, str] | None = None,
    memories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a structured Minutes of Meeting object without requiring an LLM call."""
    participants: list[str] = []
    seen_speakers: set[str] = set()
    for seg in source_segments or []:
        if not isinstance(seg, dict):
            continue
        raw_spk = seg.get("speaker_id")
        if isinstance(raw_spk, str) and raw_spk.strip():
            label = (speaker_names or {}).get(raw_spk.strip(), raw_spk.strip())
            if label not in seen_speakers:
                seen_speakers.add(label)
                participants.append(label)
    if not participants:
        participants = ["Participant(s) in recording"]

    mem_list = memories or []
    discussion_points = [str(m.get("summary") or m.get("content") or m.get("title") or "").strip() for m in mem_list if str(m.get("summary") or m.get("content") or m.get("title") or "").strip()][:8]
    decisions: list[str] = []
    action_items: list[dict[str, str]] = []
    for m in mem_list:
        for d in m.get("decisions") or []:
            if isinstance(d, str) and d.strip() and d.strip() not in decisions:
                decisions.append(d.strip())
        for a in m.get("action_items") or []:
            if isinstance(a, str) and a.strip():
                action_items.append({"owner": "Assigned in meeting", "task": a.strip(), "due": "TBD"})

    summary = discussion_points[0] if discussion_points else (transcript.strip()[:320] or "Transcript captured.")
    return {
        "title": title,
        "date": date_label,
        "agenda": summary[:220],
        "participants": participants,
        "summary": summary,
        "discussion_points": discussion_points or ([transcript.strip()[:260]] if transcript.strip() else []),
        "decisions": decisions,
        "action_items": action_items,
        "next_steps": [item["task"] for item in action_items[:5]],
        "ai_generated": False,
    }


def _format_agenda_value(raw_agenda: Any) -> str:
    if isinstance(raw_agenda, list):
        return "; ".join(str(item).strip() for item in raw_agenda if str(item).strip())[:600]
    if isinstance(raw_agenda, str):
        return raw_agenda.strip()[:600]
    return ""


def _parse_mom_json(raw: str, fallback_title: str, fallback_date: str) -> dict[str, Any]:
    try:
        parsed = json.loads(strip_json_fences(raw))
    except json.JSONDecodeError as error:
        raise ProviderFailure("MOM_GENERATION_FAILED", "The AI provider returned invalid MoM JSON.") from error
    if not isinstance(parsed, dict):
        raise ProviderFailure("MOM_GENERATION_FAILED", "The AI provider returned an invalid MoM object.")

    raw_actions = parsed.get("action_items") if isinstance(parsed.get("action_items"), list) else []
    normalized_actions: list[dict[str, str]] = []
    for item in raw_actions[:20]:
        if isinstance(item, dict) and str(item.get("task") or "").strip():
            normalized_actions.append(
                {
                    "owner": str(item.get("owner") or "Unassigned").strip()[:80],
                    "task": str(item["task"]).strip()[:300],
                    "due": str(item.get("due") or "TBD").strip()[:60],
                }
            )
        elif isinstance(item, str) and item.strip():
            normalized_actions.append({"owner": "Unassigned", "task": item.strip()[:300], "due": "TBD"})

    return {
        "title": str(parsed.get("title") or fallback_title).strip()[:250],
        "date": str(parsed.get("date") or fallback_date).strip()[:120],
        "agenda": _format_agenda_value(parsed.get("agenda")),
        "participants": string_list(parsed.get("participants")),
        "summary": str(parsed.get("summary") or "").strip()[:2500],
        "discussion_points": string_list(parsed.get("discussion_points")),
        "decisions": string_list(parsed.get("decisions")),
        "action_items": normalized_actions,
        "next_steps": string_list(parsed.get("next_steps")),
        "ai_generated": True,
    }


def _mom_chunk_call(
    title: str,
    date_label: str,
    source_text: str,
    mem_hint: str,
    provider: str | None,
    model: str | None,
    chunk_note: str = "",
) -> dict[str, Any]:
    system = (
        "You are an expert executive assistant producing highly accurate, strictly grounded Minutes of Meeting (MoM).\n"
        "Critical accuracy rules:\n"
        "1. STRICT SPEAKER ATTRIBUTION: Pay close attention to the speaker tags on every line (e.g. [0 speaker_1 ...], [1 speaker_2 ...]). "
        "Determine WHO each speaker_id is from what that speaker_id actually says and how they are addressed! "
        "For example, if speaker_1 says 'Hi, Haram' and 'I am Nishta and I will be conducting your interview', then speaker_1 is Nishta (Interviewer), "
        "and speaker_2 (who replies 'ma'am' and introduces their B.Tech background and projects) is Haram (Candidate). "
        "NEVER attribute the candidate's answers/projects/degree to the interviewer or vice versa.\n"
        "2. NEVER invent participant names, dates, calendar years, decisions, or action items that were not spoken in the transcript. "
        "Only use a real name if it is explicitly stated in dialogue/speaker_names, and never assume a year unless stated in the Date label or transcript.\n"
        "3. Watch for multi-speaker dialogue collapsed under one speaker_id and attribute viewpoints accurately.\n"
        "4. Handle Marathi, Hindi, and Hinglish transcripts accurately: recognize code-mixed domain terms and obvious phonetic ASR slips "
        "from context WITHOUT inventing unstated facts. Write the MoM in clear, natural English.\n"
        "5. If a recording is a short greeting or mic test (< 15 meaningful words), clearly note it as a brief check/greeting with empty decisions and action_items.\n"
        "6. For substantive meetings, write agenda as a single concise plain string (NOT an array), a factual 3-5 sentence summary, "
        "and 4-10 concrete discussion_points capturing exact projects, metrics, technical topics, issues, and answers.\n"
        "Return ONLY valid JSON with keys: title, date, agenda (string), participants (array of strings), summary (string), "
        "discussion_points (array of strings), decisions (array of strings), "
        "action_items (array of objects with owner, task, due), and next_steps (array of strings)."
    )
    user_prompt = f"Meeting: {title}\nDate: {date_label}{chunk_note}\n\nTranscript:\n{source_text}{mem_hint}"
    response = generate_text([{"role": "user", "content": user_prompt}], system=system, provider=provider, model=model)
    return _parse_mom_json(response, title, date_label)


def _synthesize_multi_chunk_mom(
    title: str,
    date_label: str,
    partial_moms: list[dict[str, Any]],
    provider: str | None,
    model: str | None,
    anchor_participants: list[str] | None = None,
) -> dict[str, Any]:
    system = (
        "Combine these chronological partial Minutes of Meeting into ONE clean, cohesive, non-redundant MoM.\n"
        "Rules:\n"
        "- Preserve the exact speaker role assignments established in Part 1 (anchor_participants) — NEVER swap interviewer and candidate.\n"
        "- Merge duplicate participant entries referring to the same person.\n"
        "- Write agenda as a single concise plain string (NOT an array) and one chronological executive summary (4-6 sentences) from start to finish.\n"
        "- Deduplicate and refine discussion_points (up to 12 concrete bullets), decisions, action_items, and next_steps.\n"
        "- Never mention transcript chunk labels like 'Part 1', 'Part 2/3', etc. in summary, decisions, action_items, or next_steps.\n"
        "- Do not invent any new facts or assume a calendar year not present in the Date label or transcript.\n"
        "Return ONLY valid JSON with keys: title, date, agenda (string), participants, summary, discussion_points, decisions, action_items, next_steps."
    )
    prompt = json.dumps(
        {
            "title": title,
            "date": date_label,
            "anchor_participants": anchor_participants or [],
            "parts": partial_moms,
        },
        ensure_ascii=False,
    )
    response = generate_text([{"role": "user", "content": prompt}], system=system, provider=provider, model=model)
    return _parse_mom_json(response, title, date_label)


def generate_meeting_mom(
    title: str,
    date_label: str,
    transcript: str,
    provider: str | None = None,
    model: str | None = None,
    source_segments: list[dict[str, Any]] | None = None,
    speaker_names: dict[str, str] | None = None,
    memories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate high-accuracy structured Minutes of Meeting (MoM) JSON across the full transcript."""
    formatted_items: list[tuple[str, str]] = []
    for index, seg in enumerate(source_segments or []):
        formatted = _format_segment_line(seg, index, speaker_names=speaker_names)
        if formatted is not None:
            formatted_items.append(formatted)
    chunks = _chunk_formatted_segments(formatted_items) if formatted_items else _chunk_plain_text(transcript)

    mem_hint = ""
    if memories:
        compact_mems = [
            {
                "title": m.get("title", ""),
                "summary": m.get("summary", ""),
                "decisions": m.get("decisions", []),
                "action_items": m.get("action_items", []),
            }
            for m in memories[:15]
        ]
        mem_hint = f"\nExtracted memories:\n{json.dumps(compact_mems, ensure_ascii=False)[:3500]}"

    if len(chunks) <= 1:
        chunk_text = chunks[0][0] if chunks else transcript.strip()[:11_000]
        return _mom_chunk_call(title, date_label, chunk_text, "", provider, model)

    partial_moms: list[dict[str, Any]] = []
    speaker_hint = ""
    for idx, (chunk_text, _ids) in enumerate(chunks, start=1):
        part = _mom_chunk_call(
            title,
            date_label,
            chunk_text,
            speaker_hint,
            provider,
            model,
            chunk_note=f" (Part {idx}/{len(chunks)})",
        )
        partial_moms.append(part)
        if idx == 1 and part.get("participants"):
            speaker_hint = f"\nConfirmed participants from Part 1: {', '.join(part['participants'])}"

    speaker_context = partial_moms[0].get("participants", [])
    try:
        return _synthesize_multi_chunk_mom(
            title,
            date_label,
            partial_moms,
            provider,
            model,
            anchor_participants=speaker_context,
        )
    except Exception:
        participants: list[str] = []
        discussion_points: list[str] = []
        decisions: list[str] = []
        next_steps: list[str] = []
        summaries: list[str] = []
        actions_by_task: dict[str, dict[str, str]] = {}
        for part in partial_moms:
            participants = _merge_list_unique(participants, part.get("participants", []), limit=20)
            discussion_points = _merge_list_unique(discussion_points, part.get("discussion_points", []), limit=14)
            decisions = _merge_list_unique(decisions, part.get("decisions", []), limit=12)
            next_steps = _merge_list_unique(next_steps, part.get("next_steps", []), limit=10)
            if part.get("summary"):
                summaries.append(part["summary"])
            for act in part.get("action_items", []):
                key = act["task"].lower()
                if key not in actions_by_task:
                    actions_by_task[key] = act

        return {
            "title": partial_moms[0].get("title") or title,
            "date": partial_moms[0].get("date") or date_label,
            "agenda": partial_moms[0].get("agenda") or "",
            "participants": participants,
            "summary": " ".join(summaries)[:2500],
            "discussion_points": discussion_points,
            "decisions": decisions,
            "action_items": list(actions_by_task.values())[:20],
            "next_steps": next_steps,
            "ai_generated": True,
        }
