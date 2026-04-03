"""Abstract LLM provider interface.

All LLM interaction routes through this Protocol so callers never depend
on a specific SDK. Swap providers by changing config.llm_provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, List, Protocol, runtime_checkable


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for all LLM backends (Anthropic, OpenAI, local, …)."""

    async def complete(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: str = "text",  # "text" | "json"
    ) -> LLMResponse:
        """Single-turn completion. For JSON output pass response_format='json'."""
        ...

    async def stream(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """Stream tokens as async generator."""
        ...
