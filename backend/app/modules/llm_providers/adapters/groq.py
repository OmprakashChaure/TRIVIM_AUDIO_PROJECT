import time
from typing import Any

import httpx

from ....core.config import GROQ_API_KEY
from ..base import ProviderFailure, get_provider_api_key, json_response, post_with_retries, provider_error, required_text, set_last_token_usage


_TPD_FALLBACK_MODELS = ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile")
_TPD_COOLDOWN_UNTIL: dict[str, float] = {}


def _tpd_retry_seconds(response: httpx.Response) -> float | None:
    if response.status_code != 429:
        return None
    try:
        retry_after = float(response.headers.get("Retry-After", ""))
    except ValueError:
        retry_after = 0.0
    if response.headers.get("x-should-retry", "").lower() == "false" or retry_after > 62.0:
        return min(max(retry_after, 60.0), 900.0)
    return None


def _extract_choice_text(data: dict[str, Any]) -> str | None:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


def generate(
    messages: list[dict[str, str]],
    system: str | None,
    model: str,
    temperature: float = 0.1,
    max_tokens: int = 3072,
) -> str:
    api_key = get_provider_api_key("groq", GROQ_API_KEY)
    if not api_key:
        raise ProviderFailure("LLM_PROVIDER_AUTH_FAILED", "Set a Groq API key to enable Groq generation.")
    provider_messages = [{"role": "system", "content": system}, *messages] if system else messages
    now = time.monotonic()
    ordered = [model] + [m for m in _TPD_FALLBACK_MODELS if m != model]
    candidate_models = [m for m in ordered if _TPD_COOLDOWN_UNTIL.get(m, 0.0) <= now] or ordered
    response: httpx.Response | None = None
    used_model = model
    parsed_data: dict[str, Any] | None = None
    generated_text: str | None = None
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        for idx, candidate in enumerate(candidate_models):
            used_model = candidate
            payload: dict[str, Any] = {
                "model": candidate,
                "messages": provider_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if "gpt-oss" in candidate:
                payload["reasoning_effort"] = "low"
            response = post_with_retries(
                client,
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            if response.is_success:
                parsed_data = json_response(response)
                generated_text = _extract_choice_text(parsed_data)
                if generated_text:
                    break
                if idx + 1 < len(candidate_models):
                    continue
                break
            tpd_wait = _tpd_retry_seconds(response)
            if tpd_wait is not None:
                _TPD_COOLDOWN_UNTIL[candidate] = time.monotonic() + tpd_wait
                if idx + 1 < len(candidate_models):
                    continue
            break
    assert response is not None
    if not response.is_success:
        raise provider_error(response)
    data = parsed_data if parsed_data is not None else json_response(response)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    set_last_token_usage(
        "groq",
        used_model,
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
    )
    if generated_text:
        return generated_text
    try:
        return required_text(data["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as error:
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The Groq response did not contain generated text.") from error
