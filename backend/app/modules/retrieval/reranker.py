import json
import logging
from typing import Any

import httpx

from ...core.config import RERANKER_ENABLED
from ..llm_providers.base import ProviderFailure, strip_json_fences
from ..llm_providers.orchestrator import generate_text

logger = logging.getLogger(__name__)


def _candidate_payload(memory: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": memory.id,
        "title": str(getattr(memory, "title", "") or "")[:140],
        "content": str(getattr(memory, "content", "") or getattr(memory, "summary", "") or "")[:400],
    }
    memory_type = getattr(memory, "memory_type", None)
    if memory_type:
        payload["memory_type"] = memory_type
    for field in ("topics", "entities", "decisions", "action_items"):
        values = getattr(memory, field, None)
        if isinstance(values, list) and values:
            payload[field] = [str(item)[:120] for item in values[:8]]
    return payload


def rerank_candidates(
    query: str,
    candidates: list[tuple[Any, float]],
    top_k: int,
    provider: str | None = None,
    model: str | None = None,
    has_llm_credential: bool = False,
) -> tuple[list[tuple[Any, float]], bool]:
    """Reorder candidate memories semantically using the configured frontier LLM."""
    if not RERANKER_ENABLED or len(candidates) <= 1 or not has_llm_credential or not provider:
        return candidates[:top_k], False

    pool_size = min(len(candidates), max(top_k * 4, 15), 20)
    items_payload = [_candidate_payload(memory) for memory, _score in candidates[:pool_size]]
    system = (
        "You are a precision search reranker for personal meeting and voice-note memories. "
        "Given a user query and candidate memories (with title, content, and optional topics, entities, decisions, "
        "and action_items), return ONLY valid JSON with key ranked_ids containing the candidate id strings sorted "
        "from most relevant to least relevant. Include only IDs from the provided list."
    )
    prompt = json.dumps({"query": query, "candidates": items_payload}, ensure_ascii=False)
    try:
        raw = generate_text([{"role": "user", "content": prompt}], system=system, provider=provider, model=model)
        parsed = json.loads(strip_json_fences(raw))
        ranked_ids = parsed.get("ranked_ids") if isinstance(parsed, dict) else None
        if not isinstance(ranked_ids, list):
            return candidates[:top_k], False
    except (ProviderFailure, httpx.TimeoutException, httpx.RequestError, json.JSONDecodeError, TypeError, ValueError):
        logger.info("Semantic reranker skipped or fell back to hybrid scores.")
        return candidates[:top_k], False

    by_id = {memory.id: (memory, score) for memory, score in candidates}
    seen: set[str] = set()
    reranked: list[tuple[Any, float]] = []
    total = max(len(ranked_ids), 1)
    for rank_idx, candidate_id in enumerate(ranked_ids):
        if isinstance(candidate_id, str) and candidate_id in by_id and candidate_id not in seen:
            seen.add(candidate_id)
            memory, base_score = by_id[candidate_id]
            rerank_boost = 1.0 - (rank_idx / (total + 1))
            reranked.append((memory, round(0.6 * rerank_boost + 0.4 * min(base_score, 1.0), 4)))

    for memory, base_score in candidates:
        if memory.id not in seen:
            reranked.append((memory, round(0.4 * min(base_score, 1.0), 4)))

    return reranked[:top_k], True
