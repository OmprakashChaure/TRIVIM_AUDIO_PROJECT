import httpx

from ....core.config import ANTHROPIC_API_KEY, ANTHROPIC_API_VERSION
from ..base import ProviderFailure, get_provider_api_key, json_response, post_with_retries, provider_error, required_text, set_last_token_usage


def generate(messages: list[dict[str, str]], system: str | None, model: str) -> str:
    api_key = get_provider_api_key("anthropic", ANTHROPIC_API_KEY)
    if not api_key:
        raise ProviderFailure("LLM_PROVIDER_AUTH_FAILED", "Set an Anthropic API key to enable generation.")
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        response = post_with_retries(
            client,
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": ANTHROPIC_API_VERSION},
            json={
                "model": model,
                "max_tokens": 3072,
                "system": system or "",
                "messages": messages,
                "temperature": 0.2,
            },
        )
    if not response.is_success:
        raise provider_error(response)
    data = json_response(response)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    set_last_token_usage(
        "anthropic",
        model,
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
    )
    text = "".join(
        block.get("text", "")
        for block in data.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    )
    return required_text(text)
