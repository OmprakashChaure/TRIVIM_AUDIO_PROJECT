import json

import pytest

from app.modules.llm_providers.base import ProviderFailure
from app.modules.memory import service


def test_extract_memories_normalizes_structured_provider_response(monkeypatch: pytest.MonkeyPatch):
    payload = {
        "summary": "A project deadline was agreed.",
        "memories": [
            {
                "title": "Project deadline",
                "content": "The project is due Friday.",
                "memory_type": "task",
                "topics": ["project"],
                "entities": [],
                "decisions": [],
                "action_items": ["Submit Friday"],
            }
        ],
    }
    monkeypatch.setattr(service, "generate_text", lambda *_args, **_kwargs: json.dumps(payload))

    extracted = service.extract_memories("Due Friday", provider="openai", model="test-model")

    assert extracted["summary"] == "A project deadline was agreed."
    assert extracted["memories"][0]["memory_type"] == "task"
    assert extracted["memories"][0]["action_items"] == ["Submit Friday"]


def test_extract_memories_rejects_malformed_provider_response(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(service, "generate_text", lambda *_args, **_kwargs: '{"summary": "missing memories"}')

    with pytest.raises(ProviderFailure, match="expected memory schema"):
        service.extract_memories("Transcript")


def test_extract_memories_preserves_valid_source_segment_ids(monkeypatch: pytest.MonkeyPatch):
    payload = {
        "summary": "A deadline was set.",
        "memories": [
            {
                "title": "Project deadline",
                "content": "The project is due Friday.",
                "memory_type": "task",
                "source_segment_ids": ["seg-2"],
            }
        ],
    }
    monkeypatch.setattr(service, "generate_text", lambda *_args, **_kwargs: json.dumps(payload))

    extracted = service.extract_memories(
        "The project is due Friday.",
        source_segments=[
            {
                "segment_id": "seg-2",
                "start_time": 10.0,
                "end_time": 12.5,
                "text": "The project is due Friday.",
            }
        ],
    )

    assert extracted["memories"][0]["source_segment_ids"] == ["seg-2"]


def test_extract_memories_rejects_unknown_source_segment_ids(monkeypatch: pytest.MonkeyPatch):
    payload = {
        "summary": "A deadline was set.",
        "memories": [
            {
                "title": "Project deadline",
                "content": "The project is due Friday.",
                "memory_type": "task",
                "source_segment_ids": ["not-provided"],
            }
        ],
    }
    monkeypatch.setattr(service, "generate_text", lambda *_args, **_kwargs: json.dumps(payload))

    with pytest.raises(ProviderFailure, match="unknown transcript segment"):
        service.extract_memories(
            "The project is due Friday.",
            source_segments=[
                {
                    "segment_id": "seg-2",
                    "start_time": 10.0,
                    "end_time": 12.5,
                    "text": "The project is due Friday.",
                }
            ],
        )


def test_extract_memories_includes_speaker_names_and_chunks_long_transcripts(monkeypatch: pytest.MonkeyPatch):
    seen_prompts: list[str] = []

    def fake_generate(messages, **_kwargs):
        content = messages[0]["content"]
        seen_prompts.append(content)
        first_seg_id = "0" if "[0 " in content else "1"
        return json.dumps(
            {
                "summary": f"Summary for chunk {len(seen_prompts)}.",
                "memories": [
                    {
                        "title": "Architecture decision",
                        "content": f"Details from chunk {len(seen_prompts)}.",
                        "summary": "Architecture decision details.",
                        "memory_type": "semantic",
                        "topics": ["architecture"],
                        "entities": ["Alice"],
                        "decisions": ["Use pgvector"],
                        "action_items": [],
                        "source_segment_ids": [first_seg_id],
                    }
                ],
            }
        )

    monkeypatch.setattr(service, "generate_text", fake_generate)
    long_text = "x " * 3_500
    segments = [
        {"segment_id": "0", "speaker_id": "speaker_1", "start_time": 0.0, "end_time": 5.0, "text": long_text},
        {"segment_id": "1", "speaker_id": "speaker_2", "start_time": 5.0, "end_time": 10.0, "text": long_text},
    ]

    extracted = service.extract_memories(
        "full",
        source_segments=segments,
        speaker_names={"speaker_1": "Alice", "speaker_2": "Bob"},
    )

    assert len(seen_prompts) == 2
    assert "Alice" in seen_prompts[0]
    assert "Bob" in seen_prompts[1]
    assert len(extracted["memories"]) == 1
    assert set(extracted["memories"][0]["source_segment_ids"]) == {"0", "1"}
    assert "Chunk 1" in extracted["summary"] or "Summary for chunk 1." in extracted["summary"]


def test_generate_meeting_mom_chunks_full_transcript_and_merges(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_generate(messages, **_kwargs):
        calls.append(messages[0]["content"])
        part = len(calls)
        if part <= 2:
            return json.dumps(
                {
                    "title": "Interview Sync",
                    "date": "Friday, Dec 11, 2026",
                    "agenda": "Technical interview and project discussion",
                    "participants": ["Nishta (Interviewer)", "Haram"] if part == 1 else ["Nishta (Interviewer)"],
                    "summary": f"Part {part} detailed summary.",
                    "discussion_points": [f"Discussion point from part {part}"],
                    "decisions": [f"Decision {part}"],
                    "action_items": [{"owner": "Nishta", "task": f"Follow up {part}", "due": "Monday"}],
                    "next_steps": [f"Next step {part}"],
                }
            )
        return json.dumps(
            {
                "title": "Interview Sync",
                "date": "Friday, Dec 11, 2026",
                "agenda": "Technical interview and project discussion",
                "participants": ["Nishta (Interviewer)", "Haram"],
                "summary": "Unified cohesive summary across parts 1 and 2.",
                "discussion_points": ["Discussion point from part 1", "Discussion point from part 2"],
                "decisions": ["Decision 1", "Decision 2"],
                "action_items": [
                    {"owner": "Nishta", "task": "Follow up 1", "due": "Monday"},
                    {"owner": "Nishta", "task": "Follow up 2", "due": "Monday"},
                ],
                "next_steps": ["Next step 1", "Next step 2"],
            }
        )

    monkeypatch.setattr(service, "generate_text", fake_generate)
    long_text = "x " * 3_500
    segments = [
        {"segment_id": "0", "speaker_id": "speaker_1", "start_time": 0.0, "end_time": 5.0, "text": long_text},
        {"segment_id": "1", "speaker_id": "speaker_2", "start_time": 5.0, "end_time": 10.0, "text": long_text},
    ]

    mom = service.generate_meeting_mom(
        "Interview Sync",
        "Friday, Dec 11, 2026",
        "full",
        source_segments=segments,
        speaker_names={"speaker_1": "Nishta"},
    )

    assert len(calls) == 3
    assert mom["ai_generated"] is True
    assert "Nishta (Interviewer)" in mom["participants"]
    assert "Haram" in mom["participants"]
    assert len(mom["discussion_points"]) == 2
    assert len(mom["decisions"]) == 2
    assert len(mom["action_items"]) == 2
