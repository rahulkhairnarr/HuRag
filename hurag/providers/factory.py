"""Provider factory — resolves LLM + embedder from config."""

from __future__ import annotations

from hurag.config import Settings
from hurag.providers.embedder import get_embedder
from hurag.providers.litellm_provider import LiteLLMProvider


def get_llm_provider(settings: Settings) -> LiteLLMProvider:
    """Return the LiteLLM-backed provider configured by settings.

    LiteLLM model string conventions:
      Anthropic  → "claude-opus-4-5"
      OpenAI     → "gpt-4o"
      Ollama     → "ollama/llama3"
      Groq       → "groq/llama3-70b-8192"

    The llm_provider setting selects the default model when llm_model is not set.
    Set LLM_MODEL in .env to override with any litellm model string.
    """
    provider = settings.llm_provider.lower()

    if provider == "anthropic":
        model = settings.anthropic_model
    elif provider == "openai":
        model = settings.openai_model
    else:
        # Allow arbitrary litellm model strings via llm_provider field
        model = provider

    return LiteLLMProvider(model=model)


def get_embedder_from_settings(settings: Settings):
    """Return embedder based on embedding_provider config."""
    return get_embedder(
        provider=settings.embedding_provider,
        model=(
            settings.openai_embedding_model
            if settings.embedding_provider == "openai"
            else settings.local_embedding_model
        ),
        api_key=settings.openai_api_key if settings.embedding_provider == "openai" else None,
    )
