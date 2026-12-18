from typing import Any

import httpx

from ....core.config import OPENAI_API_KEY
from ..base import ProviderFailure, get_provider_api_key, json_response, post_with_retries, provider_error, required_text, set_last_token_usage


def generate(messages: list[dict[str, str]], system: str | None, model: str) -> str:
    api_key = get_provider_api_key("openai", OPENAI_API_KEY)
    if not api_key:
        raise ProviderFailure("LLM_PROVIDER_AUTH_FAILED", "Set an OpenAI API key to enable generation.")
    provider_messages = [{"role": "system", "content": system}, *messages] if system else messages
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        response = post_with_retries(
            client,
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": provider_messages, "temperature": 0.2},
        )
    if not response.is_success:
        raise provider_error(response)
    data: dict[str, Any] = json_response(response)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    set_last_token_usage(
        "openai",
        model,
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
    )
    try:
        return required_text(data["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as error:
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The OpenAI response did not contain generated text.") from error
