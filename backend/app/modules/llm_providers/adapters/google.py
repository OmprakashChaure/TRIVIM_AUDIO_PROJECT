import httpx

from ....core.config import GOOGLE_API_KEY
from ..base import ProviderFailure, get_provider_api_key, json_response, post_with_retries, provider_error, required_text, set_last_token_usage


def generate(messages: list[dict[str, str]], system: str | None, model: str) -> str:
    api_key = get_provider_api_key("google", GOOGLE_API_KEY)
    if not api_key:
        raise ProviderFailure("LLM_PROVIDER_AUTH_FAILED", "Set a Google Gemini API key to enable generation.")
    contents = [
        {
            "role": "model" if message["role"] == "assistant" else "user",
            "parts": [{"text": message["content"]}],
        }
        for message in messages
    ]
    payload = {"contents": contents, "generationConfig": {"temperature": 0.2, "maxOutputTokens": 3072}}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        response = post_with_retries(
            client,
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": api_key},
            json=payload,
        )
    if not response.is_success:
        raise provider_error(response)
    data = json_response(response)
    usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    set_last_token_usage(
        "google",
        model,
        int(usage.get("promptTokenCount") or 0),
        int(usage.get("candidatesTokenCount") or 0),
    )
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return required_text("".join(part.get("text", "") for part in parts if isinstance(part, dict)))
    except (KeyError, IndexError, TypeError) as error:
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The Google response did not contain generated text.") from error
