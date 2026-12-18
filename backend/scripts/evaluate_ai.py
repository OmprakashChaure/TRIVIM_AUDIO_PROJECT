"""Automated AI evaluation harness for ASR, Diarization, Retrieval, and Schema Validity (SRS §8.9)."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.modules.agents.tools import validate_tool_call
from app.modules.embeddings.service import cosine_similarity, local_embed_text
from app.modules.memory.service import MEMORY_TYPES

DEFAULT_DATASET_PATH = BACKEND_ROOT / "tests" / "fixtures" / "eval_dataset.json"


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r_word in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_word in enumerate(hyp, start=1):
            cost = 0 if r_word == h_word else 1
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(ref)


def diarization_error_rate(
    ref_segments: list[dict[str, Any]],
    hyp_segments: list[dict[str, Any]],
    step: float = 0.1,
) -> float:
    max_end = max(
        [float(s["end"]) for s in ref_segments + hyp_segments] or [0.0]
    )
    if max_end <= 0.0:
        return 0.0
    total_frames = 0
    error_frames = 0
    t = step * 0.5
    while t < max_end:
        ref_spk = next((s["speaker"] for s in ref_segments if s["start"] <= t < s["end"]), None)
        hyp_spk = next((s["speaker"] for s in hyp_segments if s["start"] <= t < s["end"]), None)
        if ref_spk is not None or hyp_spk is not None:
            total_frames += 1
            if ref_spk != hyp_spk:
                error_frames += 1
        t += step
    return (error_frames / total_frames) if total_frames else 0.0


def _score_corpus(query: str, corpus: list[dict[str, Any]]) -> list[str]:
    q_vec = local_embed_text(query)
    q_tokens = set(_normalize_words(query))
    scored: list[tuple[float, str]] = []
    for doc in corpus:
        text = f"{doc['title']} {doc['content']}"
        d_vec = local_embed_text(text)
        vec_sim = cosine_similarity(q_vec, d_vec)
        d_tokens = set(_normalize_words(text))
        lex_sim = (len(q_tokens & d_tokens) / max(len(q_tokens), 1))
        score = (0.65 * vec_sim) + (0.35 * lex_sim)
        scored.append((score, doc["id"]))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc_id for _, doc_id in scored]


def _validate_memory_sample(payload: dict[str, Any]) -> bool:
    items = payload.get("memories")
    if not isinstance(items, list) or not items:
        return False
    for item in items:
        if not isinstance(item, dict):
            return False
        if not str(item.get("title", "")).strip() or not str(item.get("content", "")).strip():
            return False
        if item.get("memory_type") not in MEMORY_TYPES:
            return False
        importance = item.get("importance")
        if not isinstance(importance, int) or not (1 <= importance <= 5):
            return False
    return True


def evaluate_dataset(dataset_path: Path = DEFAULT_DATASET_PATH, k: int = 3) -> dict[str, Any]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))

    asr_cases = data["asr_cases"]
    wers = [word_error_rate(case["reference"], case["hypothesis"]) for case in asr_cases]
    ders = [diarization_error_rate(case["ref_segments"], case["hyp_segments"]) for case in asr_cases]

    corpus = data["corpus"]
    queries = data["retrieval_queries"]
    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    for item in queries:
        ranked = _score_corpus(item["query"], corpus)
        relevant = set(item["relevant_ids"])
        top_k = ranked[:k]
        hits = sum(1 for doc_id in top_k if doc_id in relevant)
        recalls.append(hits / max(len(relevant), 1))

        rr = 0.0
        for idx, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                rr = 1.0 / idx
                break
        rrs.append(rr)

        dcg = sum(
            (1.0 / math.log2(idx + 1)) if doc_id in relevant else 0.0
            for idx, doc_id in enumerate(top_k, start=1)
        )
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
        ndcgs.append((dcg / idcg) if idcg > 0 else 0.0)

    valid_schemas = 0
    schema_samples = data["schema_samples"]
    for sample in schema_samples:
        kind = sample["kind"]
        if kind == "memory_extraction" and _validate_memory_sample(sample["payload"]):
            valid_schemas += 1
        elif kind == "agent_tool_call":
            try:
                validate_tool_call(sample["tool"], sample["arguments"])
                valid_schemas += 1
            except Exception:
                pass

    return {
        "asr": {
            "cases": len(asr_cases),
            "avg_wer": round(sum(wers) / max(len(wers), 1), 4),
            "avg_der": round(sum(ders) / max(len(ders), 1), 4),
        },
        "retrieval": {
            "k": k,
            "queries": len(queries),
            f"recall_at_{k}": round(sum(recalls) / max(len(recalls), 1), 4),
            "mrr": round(sum(rrs) / max(len(rrs), 1), 4),
            f"ndcg_at_{k}": round(sum(ndcgs) / max(len(ndcgs), 1), 4),
        },
        "schema_validity": {
            "valid": valid_schemas,
            "total": len(schema_samples),
            "rate": round(valid_schemas / max(len(schema_samples), 1), 4),
        },
    }


def main() -> int:
    report = evaluate_dataset()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
