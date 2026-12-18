import contextvars
from contextlib import contextmanager
import re
import time
from typing import Any, Iterator

import httpx

_LAST_TOKEN_USAGE: contextvars.ContextVar[dict[str, int | str] | None] = contextvars.ContextVar(
    "memo_last_token_usage", default=None
)
_ACTIVE_API_KEYS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "memo_active_api_keys", default=None
)
_STT_OVERRIDE: contextvars.ContextVar[tuple[str | None, str | None]] = contextvars.ContextVar(
    "memo_stt_override", default=(None, None)
)


@contextmanager
def use_stt_provider_override(provider: str | None, model: str | None = None) -> Iterator[None]:
    """Temporarily bind an explicit STT provider and model for the current execution context."""
    clean_provider = provider.strip().lower() if isinstance(provider, str) and provider.strip() else None
    clean_model = model.strip() if isinstance(model, str) and model.strip() else None
    token = _STT_OVERRIDE.set((clean_provider, clean_model))
    try:
        yield
    finally:
        _STT_OVERRIDE.reset(token)


def get_stt_provider_override() -> tuple[str | None, str | None]:
    """Return the active (provider, model) STT override for the current execution context."""
    return _STT_OVERRIDE.get()


@contextmanager
def use_provider_api_keys(keys: dict[str, str] | None) -> Iterator[None]:
    """Temporarily bind per-user provider API keys for the current execution context."""
    cleaned = {
        str(k).strip().lower(): str(v).strip()
        for k, v in (keys or {}).items()
        if str(k).strip() and str(v).strip()
    }
    token = _ACTIVE_API_KEYS.set(cleaned or None)
    try:
        yield
    finally:
        _ACTIVE_API_KEYS.reset(token)


def get_provider_api_key(provider: str, default_key: str) -> str:
    """Return the context-scoped user API key for provider if present, else default_key."""
    overrides = _ACTIVE_API_KEYS.get()
    if overrides:
        override = overrides.get(provider.strip().lower())
        if override:
            return override
    return default_key


def set_last_token_usage(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    _LAST_TOKEN_USAGE.set(
        {
            "provider": provider,
            "model": model,
            "input_tokens": max(0, int(input_tokens)),
            "output_tokens": max(0, int(output_tokens)),
        }
    )


def pop_last_token_usage() -> dict[str, int | str] | None:
    value = _LAST_TOKEN_USAGE.get()
    _LAST_TOKEN_USAGE.set(None)
    return value


class ProviderFailure(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def provider_error(response: httpx.Response) -> ProviderFailure:
    if response.status_code == 401:
        return ProviderFailure("LLM_PROVIDER_AUTH_FAILED", "The configured provider rejected its credentials.")
    if response.status_code == 429:
        return ProviderFailure("LLM_PROVIDER_RATE_LIMIT", "The configured provider rate limit was reached.")
    if response.status_code == 408 or response.status_code >= 500:
        return ProviderFailure("LLM_PROVIDER_UNAVAILABLE", "The configured provider is temporarily unavailable.")
    return ProviderFailure("INVALID_PROVIDER_RESPONSE", f"The provider returned HTTP {response.status_code}.")


def post_with_retries(client: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
    for attempt in range(4):
        try:
            response = client.post(url, **kwargs)
        except httpx.RequestError:
            if attempt == 3:
                raise
            time.sleep(0.5 * (2**attempt))
            continue
        if response.status_code not in {408, 429} and response.status_code < 500:
            return response
        if attempt == 3:
            return response
        if response.headers.get("x-should-retry", "").lower() == "false":
            return response
        try:
            retry_after = float(response.headers.get("Retry-After", ""))
        except ValueError:
            retry_after = 2.0 * (2**attempt) if response.status_code == 429 else 0.25 * (2**attempt)
        if retry_after > 62.0:
            return response
        max_wait = 62.0 if response.status_code == 429 else 2.0
        time.sleep(min(max(retry_after, 0.0), max_wait))
    raise RuntimeError("The provider request retry loop exited unexpectedly.")


def json_response(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError as error:
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The provider returned invalid JSON.") from error
    if not isinstance(data, dict):
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The provider returned an invalid response object.")
    return data


def required_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The AI provider returned an empty or invalid response.")
    return value.strip()


def strip_json_fences(raw: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj > start_obj and (not text.startswith("{") or not text.endswith("}")):
        return text[start_obj : end_obj + 1].strip()
    return text


def string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [entry.strip() for entry in value if isinstance(entry, str) and entry.strip()][:30]
