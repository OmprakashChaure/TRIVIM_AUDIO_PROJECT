from ...core.config import LLM_MODEL, LLM_PROVIDER
from .adapters import anthropic, google, groq, openai
from .base import ProviderFailure


def generate_text(
    messages: list[dict[str, str]],
    system: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    selected_provider = provider or LLM_PROVIDER
    selected_model = model or LLM_MODEL
    adapter = {
        "openai": openai.generate,
        "anthropic": anthropic.generate,
        "google": google.generate,
        "groq": groq.generate,
    }.get(selected_provider)
    if adapter is None:
        raise ProviderFailure("LLM_PROVIDER_UNAVAILABLE", f"Unsupported LLM_PROVIDER: {selected_provider}.")
    return adapter(messages, system, selected_model)
