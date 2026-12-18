"""Provider usage metering and estimated cost reporting."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ...infrastructure.database.models import UsageEvent

logger = logging.getLogger(__name__)

# Approximate per-1M-token rates (USD) and per-second ASR rates for transparent reporting.
_TOKEN_RATES_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "qwen/qwen3-embedding-0.6b": (0.01, 0.0),
}

_PROVIDER_DEFAULT_TOKEN_RATES_PER_M: dict[str, tuple[float, float]] = {
    "groq": (0.15, 0.60),
    "openai": (0.50, 1.50),
    "anthropic": (3.00, 15.00),
    "google": (0.15, 0.60),
    "huggingface": (0.01, 0.0),
    "local": (0.0, 0.0),
    "local_neural": (0.0, 0.0),
}

_ASR_RATES_PER_SECOND: dict[str, float] = {
    "deepgram": 0.0043 / 60.0,
    "openai": 0.0060 / 60.0,
}


def estimate_cost_usd(
    provider: str,
    model: str,
    input_units: float,
    output_units: float,
    unit_type: str,
) -> float:
    prov = provider.strip().lower()
    mod = model.strip().lower()
    if prov in {"local", "local_neural", "sentence_transformers"}:
        return 0.0
    if unit_type == "seconds":
        return round(max(input_units, 0.0) * _ASR_RATES_PER_SECOND.get(prov, 0.0001), 6)
    in_rate, out_rate = _TOKEN_RATES_PER_M.get(
        mod, _PROVIDER_DEFAULT_TOKEN_RATES_PER_M.get(prov, (0.20, 0.60))
    )
    cost = (max(input_units, 0.0) * in_rate + max(output_units, 0.0) * out_rate) / 1_000_000.0
    return round(cost, 6)


def record_usage_event(
    db: Session,
    user_id: str | None,
    operation: str,
    provider: str,
    model: str,
    input_units: float,
    output_units: float = 0.0,
    unit_type: str = "tokens",
) -> None:
    """Persist a provider usage event without disrupting the primary operation on error."""
    try:
        cost = estimate_cost_usd(provider, model, input_units, output_units, unit_type)
        db.add(
            UsageEvent(
                user_id=user_id,
                operation=operation,
                provider=provider,
                model=model[:120],
                input_units=float(max(input_units, 0.0)),
                output_units=float(max(output_units, 0.0)),
                unit_type=unit_type,
                estimated_cost_usd=cost,
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        logger.debug("Skipped persisting usage event for operation '%s'.", operation)


def summarize_usage(
    db: Session,
    user_id: str | None = None,
    days: int = 30,
) -> dict[str, Any]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(days, 1))
    query = select(UsageEvent).where(UsageEvent.created_at >= cutoff)
    if user_id is not None:
        query = query.where(UsageEvent.user_id == user_id)
    events = list(db.scalars(query.order_by(UsageEvent.created_at.desc())).all())

    by_provider: dict[str, dict[str, Any]] = {}
    by_operation: dict[str, dict[str, Any]] = {}
    total_cost = 0.0
    total_tokens = 0.0
    total_audio_seconds = 0.0

    for event in events:
        total_cost += event.estimated_cost_usd
        if event.unit_type == "seconds":
            total_audio_seconds += event.input_units
        else:
            total_tokens += event.input_units + event.output_units

        prov_bucket = by_provider.setdefault(
            event.provider,
            {"provider": event.provider, "calls": 0, "input_units": 0.0, "output_units": 0.0, "estimated_cost_usd": 0.0},
        )
        prov_bucket["calls"] += 1
        prov_bucket["input_units"] = round(prov_bucket["input_units"] + event.input_units, 3)
        prov_bucket["output_units"] = round(prov_bucket["output_units"] + event.output_units, 3)
        prov_bucket["estimated_cost_usd"] = round(prov_bucket["estimated_cost_usd"] + event.estimated_cost_usd, 6)

        op_bucket = by_operation.setdefault(
            event.operation,
            {"operation": event.operation, "calls": 0, "estimated_cost_usd": 0.0},
        )
        op_bucket["calls"] += 1
        op_bucket["estimated_cost_usd"] = round(op_bucket["estimated_cost_usd"] + event.estimated_cost_usd, 6)

    return {
        "window_days": days,
        "total_calls": len(events),
        "total_tokens": int(round(total_tokens)),
        "total_audio_seconds": round(total_audio_seconds, 2),
        "total_estimated_cost_usd": round(total_cost, 6),
        "by_provider": sorted(by_provider.values(), key=lambda x: x["calls"], reverse=True),
        "by_operation": sorted(by_operation.values(), key=lambda x: x["calls"], reverse=True),
    }
