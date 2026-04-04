"""LiteLLM-backed provider — supports 100+ models via a unified interface.

Model string examples:
  "claude-opus-4-5"          → Anthropic Claude
  "gpt-4o"                   → OpenAI GPT-4o
  "ollama/llama3"            → local Ollama
  "gemini/gemini-pro"        → Google Gemini
  "groq/llama3-70b-8192"    → Groq

Just set LLM_PROVIDER=litellm and LLM_MODEL=<any litellm model string>.
API keys are read from the standard env vars (ANTHROPIC_API_KEY, etc.).
"""

from __future__ import annotations

import json
from typing import AsyncIterator, List

import litellm
from litellm import acompletion

from hurag.providers.base import LLMMessage, LLMResponse

# Suppress LiteLLM's verbose startup logging
litellm.suppress_debug_info = True


def _to_litellm_messages(messages: List[LLMMessage]) -> List[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


class LiteLLMProvider:
    """Provider implementation backed by LiteLLM.

    Embedding is handled separately (sentence-transformers or OpenAI)
    so this class only handles chat completion and streaming.
    """

    def __init__(self, model: str, **kwargs):
        self._model = model
        self._kwargs = kwargs  # e.g. api_base for Ollama

    async def complete(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: str = "text",
    ) -> LLMResponse:
        lm_messages = _to_litellm_messages(messages)
        kwargs = dict(
            model=self._model,
            messages=lm_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **self._kwargs,
        )
        if response_format == "json":
            kwargs["response_format"] = {"type": "json_object"}

        response = await acompletion(**kwargs)
        content = response.choices[0].message.content or ""
        usage = response.usage or {}
        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
        )

    async def stream(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        lm_messages = _to_litellm_messages(messages)
        try:
            response = await acompletion(
                model=self._model,
                messages=lm_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **self._kwargs,
            )
            async for chunk in response:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except litellm.RateLimitError:
            raise
        except Exception as e:
            # MidStreamFallbackError wraps RateLimitError as its cause
            cause = getattr(e, "original_exception", None) or getattr(e, "__cause__", None)
            if isinstance(cause, litellm.RateLimitError):
                raise cause from e
            raise
