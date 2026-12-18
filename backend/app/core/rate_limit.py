"""Distributed Redis-backed rate limiter with process-local fallback."""

from __future__ import annotations

import math
import time
from typing import Any

from .config import RATE_LIMIT_BACKEND, RATE_LIMIT_REDIS_URL

_RATE_LIMIT_HITS: dict[tuple[str, str], list[float]] = {}
_REDIS_CLIENT: Any | None = None
_REDIS_UNAVAILABLE_UNTIL = 0.0


def _get_redis_client():
    global _REDIS_CLIENT, _REDIS_UNAVAILABLE_UNTIL
    if RATE_LIMIT_BACKEND == "memory":
        return None
    now = time.monotonic()
    if now < _REDIS_UNAVAILABLE_UNTIL:
        return None
    if _REDIS_CLIENT is not None:
        return _REDIS_CLIENT
    try:
        import redis

        client = redis.Redis.from_url(
            RATE_LIMIT_REDIS_URL,
            socket_connect_timeout=0.3,
            socket_timeout=0.3,
            decode_responses=True,
        )
        client.ping()
        _REDIS_CLIENT = client
        return client
    except Exception:
        _REDIS_CLIENT = None
        _REDIS_UNAVAILABLE_UNTIL = now + 30.0
        return None


def redis_rate_limit_active() -> bool:
    return _get_redis_client() is not None


def check_rate_limit(
    client_id: str,
    bucket: str,
    limit: int,
    window: int,
    fallback_hits: dict[tuple[str, str], list[float]] | None = None,
) -> int | None:
    """Return Retry-After seconds if rate limit exceeded, else None."""
    client = _get_redis_client()
    if client is not None:
        key = f"memo:rl:{bucket}:{client_id}"
        try:
            count = int(client.incr(key))
            if count == 1:
                client.expire(key, window)
            if count > limit:
                ttl = int(client.ttl(key))
                return max(1, ttl if ttl > 0 else window)
            return None
        except Exception:
            global _REDIS_CLIENT, _REDIS_UNAVAILABLE_UNTIL
            _REDIS_CLIENT = None
            _REDIS_UNAVAILABLE_UNTIL = time.monotonic() + 30.0

    store = fallback_hits if fallback_hits is not None else _RATE_LIMIT_HITS
    now = time.monotonic()
    key_tuple = (client_id, bucket)
    hits = [hit for hit in store.get(key_tuple, []) if now - hit < window]
    if len(hits) >= limit:
        store[key_tuple] = hits
        return max(1, math.ceil(window - (now - hits[0])))
    hits.append(now)
    store[key_tuple] = hits
    if len(store) > 10_000:
        for old_key, old_hits in list(store.items()):
            if not old_hits or now - old_hits[-1] >= 3600:
                store.pop(old_key, None)
    return None
