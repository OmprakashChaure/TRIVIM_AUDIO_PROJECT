import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.modules.agents.tools import available_tools_catalog, validate_tool_call
from app.modules.embeddings import service as embedding_service
from app.modules.embeddings.service import (
    build_memory_embedding_text,
    cosine_similarity,
    is_local_embedding_provider,
    local_embed_text,
    neural_local_embed_text,
)
from app.modules.llm_providers.base import ProviderFailure, strip_json_fences
from app.modules.retrieval import reranker
from scripts.evaluate_ai import diarization_error_rate, evaluate_dataset, word_error_rate


def test_local_embeddings_are_normalized_and_semantically_aligned():
    vec_a = local_embed_text("Quarterly security TLS rotation before Friday release", dimensions=1536)
    vec_b = local_embed_text("Security release requires TLS certificate rotation", dimensions=1536)
    vec_c = local_embed_text("Chocolate cake baking temperature and frosting recipe", dimensions=1536)

    assert len(vec_a) == 1536
    norm = math.sqrt(sum(v * v for v in vec_a))
    assert math.isclose(norm, 1.0, rel_tol=1e-4)
    assert cosine_similarity(vec_a, vec_b) > cosine_similarity(vec_a, vec_c)


def test_strip_json_fences_handles_markdown_blocks():
    fenced = '```json\n{"ok": true, "count": 2}\n```'
    assert json.loads(strip_json_fences(fenced)) == {"ok": True, "count": 2}


def test_rerank_candidates_orders_and_falls_back(monkeypatch):
    mem_1 = SimpleNamespace(id="m-1", title="Lunch order", summary="Order sandwiches", content="Order sandwiches")
    mem_2 = SimpleNamespace(
        id="m-2",
        title="TLS rotation",
        summary="Rotate certificates before prod deploy",
        content="Rotate certificates before prod deploy",
    )
    items = [(mem_1, 0.4), (mem_2, 0.35)]

    monkeypatch.setattr(
        reranker,
        "generate_text",
        lambda *_args, **_kwargs: '```json\n{"ranked_ids": ["m-2", "m-1"]}\n```',
    )
    ranked, applied = reranker.rerank_candidates(
        "TLS certificates deploy",
        items,
        top_k=2,
        provider="groq",
        model="openai/gpt-oss-20b",
        has_llm_credential=True,
    )
    assert applied is True
    assert [row.id for row, _ in ranked] == ["m-2", "m-1"]

    monkeypatch.setattr(reranker, "generate_text", lambda *_args, **_kwargs: "not valid json")
    fallback, applied_fallback = reranker.rerank_candidates(
        "TLS certificates deploy",
        items,
        top_k=2,
        provider="groq",
        model="openai/gpt-oss-20b",
        has_llm_credential=True,
    )
    assert applied_fallback is False
    assert [row.id for row, _ in fallback] == ["m-1", "m-2"]


def test_agent_tool_allowlist_and_sensitivity():
    catalog = available_tools_catalog()
    names = {entry["name"] for entry in catalog}
    assert {"search_memories", "search_transcripts", "list_action_items", "get_recording_transcript", "create_memory", "delete_memory"} <= names

    args_search, sensitive_search = validate_tool_call("search_memories", {"query": "budget", "top_k": 4})
    assert args_search["query"] == "budget"
    assert args_search["top_k"] == 4
    assert sensitive_search is False

    args_create, sensitive_create = validate_tool_call(
        "create_memory",
        {"title": "Action Item", "content": "Review PR tomorrow", "memory_type": "task", "topics": ["engineering"]},
    )
    assert sensitive_create is True
    assert args_create["memory_type"] == "task"

    with pytest.raises(ProviderFailure):
        validate_tool_call("shell_exec", {"cmd": "rm -rf /"})


def test_ai_evaluation_benchmarks():
    assert word_error_rate("hello world today", "hello world today") == 0.0
    assert diarization_error_rate(
        [{"speaker": "speaker_1", "start": 0.0, "end": 2.0}],
        [{"speaker": "speaker_1", "start": 0.0, "end": 2.0}],
    ) == 0.0

    report = evaluate_dataset()
    assert report["asr"]["avg_wer"] <= 0.15
    assert report["asr"]["avg_der"] <= 0.15
    assert report["retrieval"]["recall_at_3"] >= 0.8
    assert report["retrieval"]["mrr"] >= 0.75
    assert report["retrieval"]["ndcg_at_3"] >= 0.75
    assert report["schema_validity"]["rate"] == 1.0


def test_neural_local_embedding_padding_and_metadata_text(monkeypatch):
    class FakeArray:
        def __init__(self, vals):
            self._vals = vals

        def tolist(self):
            return list(self._vals)

    class FakeModel:
        def encode(self, text, normalize_embeddings=True, show_progress_bar=False):
            if "security" in text.lower() or "tls" in text.lower():
                return FakeArray([0.8, 0.6, 0.0, 0.0])
            return FakeArray([0.0, 0.0, 0.8, 0.6])

    monkeypatch.setattr(embedding_service, "_get_fastembed_model", lambda _name: None)
    monkeypatch.setattr(embedding_service, "_get_sentence_transformer", lambda _name: FakeModel())

    vec_a = neural_local_embed_text("Security TLS policy", dimensions=1536)
    vec_b = neural_local_embed_text("TLS certificate rotation", dimensions=1536)
    vec_c = neural_local_embed_text("Lunch sandwich order", dimensions=1536)

    assert len(vec_a) == 1536
    assert math.isclose(math.sqrt(sum(v * v for v in vec_a)), 1.0, rel_tol=1e-4)
    assert cosine_similarity(vec_a, vec_b) > cosine_similarity(vec_a, vec_c)
    assert is_local_embedding_provider("local_neural") is True
    assert is_local_embedding_provider("openai") is False

    rich_text = build_memory_embedding_text(
        "TLS Plan",
        "Rotate ingress certs.",
        topics=["security"],
        entities=["Nginx"],
        decisions=["Rotate Friday"],
        action_items=["Update secret"],
    )
    assert "Topics: security" in rich_text
    assert "Decisions: Rotate Friday" in rich_text
    assert "Action items: Update secret" in rich_text


def test_rerank_candidates_sends_rich_per_memory_fields(monkeypatch):
    captured = {}
    mem_1 = SimpleNamespace(
        id="m-1",
        title="Budget item",
        summary="Global meeting summary repeated everywhere",
        content="Approved $12k cloud infrastructure budget for Q3.",
        memory_type="semantic",
        topics=["finance"],
        entities=["AWS"],
        decisions=["Approve $12k Q3 budget"],
        action_items=["Share PO with finance"],
    )
    mem_2 = SimpleNamespace(
        id="m-2",
        title="Lunch",
        summary="Global meeting summary repeated everywhere",
        content="Order pizza for team.",
        memory_type="episodic",
        topics=[],
        entities=[],
        decisions=[],
        action_items=[],
    )

    def fake_generate(messages, **_kwargs):
        captured["payload"] = json.loads(messages[0]["content"])
        return json.dumps({"ranked_ids": ["m-1", "m-2"]})

    monkeypatch.setattr(reranker, "generate_text", fake_generate)
    ranked, applied = reranker.rerank_candidates(
        "Q3 cloud budget decision",
        [(mem_2, 0.5), (mem_1, 0.45)],
        top_k=2,
        provider="groq",
        model="openai/gpt-oss-120b",
        has_llm_credential=True,
    )
    assert applied is True
    assert [row.id for row, _ in ranked] == ["m-1", "m-2"]
    cand_1 = next(c for c in captured["payload"]["candidates"] if c["id"] == "m-1")
    assert "Approved $12k cloud infrastructure budget" in cand_1["content"]
    assert cand_1["decisions"] == ["Approve $12k Q3 budget"]
    assert cand_1["entities"] == ["AWS"]


def test_unicode_search_tokenization_preserves_non_ascii_scripts():
    from app.api.v1.endpoints.routes import _extract_search_terms, _field_token_hits

    terms = _extract_search_terms("लेआऊट काय बदलला?")
    assert "लेआऊट" in terms
    assert _field_token_hits("याचा सगळा लेआऊट चेंज झाला", terms) >= 1.0
