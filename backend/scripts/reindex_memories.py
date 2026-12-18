"""Re-index stored memories and optionally backfill memories from unextracted transcripts."""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import func, select

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.v1.endpoints.routes import _credential_configured, _provider_config
from app.core.config import OPENAI_API_KEY
from app.infrastructure.database.models import Memory, Recording, Transcript
from app.infrastructure.database.session import SessionLocal
from app.modules.embeddings.service import (
    active_embedding_model_name,
    active_embedding_provider,
    build_memory_embedding_text,
    embed_text,
)
from app.modules.memory.service import build_deterministic_mom, extract_memories, generate_meeting_mom


def backfill_unextracted_transcripts() -> tuple[int, int]:
    """Extract memories for recordings that have transcripts but zero active memories."""
    created_memories = 0
    processed_recordings = 0
    with SessionLocal() as db:
        config = _provider_config(db)
        rows = list(
            db.execute(
                select(Recording, Transcript)
                .join(Transcript, Transcript.recording_id == Recording.id)
                .order_by(Recording.created_at.desc())
            ).all()
        )
        for recording, transcript in rows:
            if not (transcript.full_text or "").strip():
                continue
            existing_count = db.scalar(
                select(func.count())
                .select_from(Memory)
                .where(Memory.recording_id == recording.id, Memory.is_deleted.is_(False))
            )
            if existing_count and existing_count > 0:
                continue
            raw_speakers = (recording.audio_metadata or {}).get("speaker_names")
            speaker_names = raw_speakers if isinstance(raw_speakers, dict) and raw_speakers else None
            template = str((recording.audio_metadata or {}).get("template") or "executive")
            try:
                extracted = extract_memories(
                    transcript.full_text,
                    config["provider"],
                    config["model"],
                    transcript.segments,
                    template=template,
                    speaker_names=speaker_names,
                )
            except Exception as error:
                print(f"Skipped recording {recording.id[:8]} ({recording.title}): {error}")
                continue
            segments_by_id = {
                str(seg.get("segment_id", idx)): seg
                for idx, seg in enumerate(transcript.segments or [])
                if isinstance(seg, dict)
            }
            for item in extracted["memories"]:
                cited = [segments_by_id[sid] for sid in item.get("source_segment_ids", []) if sid in segments_by_id]
                starts = [float(s["start_time"]) for s in cited if isinstance(s.get("start_time"), (int, float))]
                ends = [float(s["end_time"]) for s in cited if isinstance(s.get("end_time"), (int, float))]
                summary = (
                    item.get("summary")
                    or (extracted["summary"] if len(extracted["memories"]) == 1 else item["content"][:240])
                )
                db.add(
                    Memory(
                        user_id=recording.user_id,
                        recording_id=recording.id,
                        transcript_id=transcript.id,
                        memory_type=item["memory_type"],
                        title=item["title"],
                        content=item["content"],
                        summary=summary,
                        topics=item["topics"],
                        entities=item["entities"],
                        decisions=item["decisions"],
                        action_items=item["action_items"],
                        source_segment_ids=item.get("source_segment_ids", []),
                        source_start_time=min(starts) if starts else None,
                        source_end_time=max(ends) if ends else None,
                    )
                )
                created_memories += 1
            recording.status = "completed"
            db.commit()
            processed_recordings += 1
    return processed_recordings, created_memories


def reindex_all(force: bool = False) -> tuple[int, int]:
    provider = active_embedding_provider(OPENAI_API_KEY)
    model_name = active_embedding_model_name(OPENAI_API_KEY)
    if provider == "unconfigured":
        raise RuntimeError("No embedding provider is configured.")

    updated = 0
    skipped = 0
    with SessionLocal() as db:
        memories = list(db.scalars(select(Memory).where(Memory.is_deleted.is_(False))).all())
        for memory in memories:
            if not force and memory.embedding is not None and memory.embedding_model == model_name:
                skipped += 1
                continue
            text = build_memory_embedding_text(
                memory.title,
                memory.content,
                topics=memory.topics,
                entities=memory.entities,
                decisions=memory.decisions,
                action_items=memory.action_items,
            )
            vector = embed_text(text)
            if vector:
                memory.embedding = vector
                memory.embedding_model = model_name
                memory.embedding_status = "indexed"
                updated += 1
            else:
                skipped += 1
        db.commit()
    return updated, skipped


def backfill_meeting_moms(force: bool = False) -> int:
    """Generate and persist structured MoM in audio_metadata for transcribed recordings."""
    updated = 0
    with SessionLocal() as db:
        config = _provider_config(db)
        can_use_llm = bool(config.get("enabled", True) and _credential_configured(config["provider"]))
        rows = list(
            db.execute(
                select(Recording, Transcript)
                .join(Transcript, Transcript.recording_id == Recording.id)
                .order_by(Recording.created_at.desc())
            ).all()
        )
        for recording, transcript in rows:
            if not (transcript.full_text or "").strip():
                continue
            meta = dict(recording.audio_metadata or {})
            if not force and isinstance(meta.get("mom"), dict) and meta["mom"].get("summary"):
                continue
            raw_speakers = meta.get("speaker_names")
            speaker_names = raw_speakers if isinstance(raw_speakers, dict) and raw_speakers else None
            rec_date = recording.started_at or recording.created_at
            date_label = rec_date.strftime("%A, %b %d, %Y %I:%M %p") if rec_date else ""
            mems = [
                {
                    "title": m.title,
                    "summary": m.summary,
                    "content": m.content,
                    "decisions": m.decisions or [],
                    "action_items": m.action_items or [],
                }
                for m in db.scalars(
                    select(Memory).where(Memory.recording_id == recording.id, Memory.is_deleted.is_(False))
                ).all()
            ]
            if can_use_llm:
                try:
                    meta["mom"] = generate_meeting_mom(
                        recording.title,
                        date_label,
                        transcript.full_text,
                        provider=config["provider"],
                        model=config["model"],
                        source_segments=transcript.segments,
                        speaker_names=speaker_names,
                        memories=mems,
                    )
                except Exception as error:
                    print(f"MoM LLM fallback for {recording.id[:8]}: {error}")
                    meta["mom"] = build_deterministic_mom(
                        recording.title,
                        date_label,
                        transcript.full_text,
                        source_segments=transcript.segments,
                        speaker_names=speaker_names,
                        memories=mems,
                    )
            else:
                meta["mom"] = build_deterministic_mom(
                    recording.title,
                    date_label,
                    transcript.full_text,
                    source_segments=transcript.segments,
                    speaker_names=speaker_names,
                    memories=mems,
                )
            recording.audio_metadata = meta
            db.commit()
            updated += 1
    return updated


if __name__ == "__main__":
    if "--backfill" in sys.argv[1:]:
        recs, mems = backfill_unextracted_transcripts()
        print(f"Backfilled {mems} memories across {recs} recordings.")
    if "--backfill-mom" in sys.argv[1:] or "--force-mom" in sys.argv[1:]:
        mom_count = backfill_meeting_moms(force="--force-mom" in sys.argv[1:])
        print(f"Generated MoM for {mom_count} recordings.")
    force_flag = "--force" in sys.argv[1:]
    count_updated, count_skipped = reindex_all(force=force_flag)
    print(
        f"Re-indexed {count_updated} memories (skipped {count_skipped}) "
        f"using {active_embedding_provider(OPENAI_API_KEY)} ({active_embedding_model_name(OPENAI_API_KEY)})."
    )
