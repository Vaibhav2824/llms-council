"""Anthropic Claude API integration for LLMs Council framework.

Supports Claude 2, Claude 3 (Opus, Sonnet, Haiku) and streaming responses.
"""

import os
from collections.abc import AsyncIterator, Iterator

from llms_council.llm.base_client import LLMClient, LLMMessage, LLMProvider, LLMResponse


class AnthropicClient(LLMClient):
    """Anthropic Claude API client."""

    def __init__(
        self,
        model: str = "claude-3-sonnet-20240229",
        api_key: str | None = None,
        timeout: int = 30
    ):
        """Initialize Anthropic client.

        Args:
            model: Model name (claude-3-opus, claude-3-sonnet, claude-3-haiku, etc.)
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            timeout: Request timeout in seconds
        """
        try:
            from anthropic import Anthropic, AsyncAnthropic
            self._anthropic = Anthropic
            self._async_anthropic = AsyncAnthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package required. Install with: pip install anthropic"
            ) from exc

        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError(
                "Anthropic API key not provided and ANTHROPIC_API_KEY not set"
            )

        # Initialize clients
        self.client = self._anthropic(api_key=self.api_key, timeout=timeout)
        self.async_client = self._async_anthropic(api_key=self.api_key, timeout=timeout)

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Generate a response using Anthropic API."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            **kwargs
        )

        return LLMResponse(
            content=response.content[0].text,
            model=self.model,
            tokens_used={
                'input': response.usage.input_tokens,
                'output': response.usage.output_tokens
            },
            finish_reason=response.stop_reason,
            raw_response=response
        )

    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Chat with Anthropic using message history."""
        # Separate system prompt from messages
        system_prompt = ""
        api_messages = []

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                api_messages.append({"role": msg.role, "content": msg.content})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=api_messages,
            temperature=temperature,
            **kwargs
        )

        return LLMResponse(
            content=response.content[0].text,
            model=self.model,
            tokens_used={
                'input': response.usage.input_tokens,
                'output': response.usage.output_tokens
            },
            finish_reason=response.stop_reason,
            raw_response=response
        )

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> Iterator[str]:
        """Stream tokens from Anthropic."""
        with self.client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            **kwargs
        ) as stream:
            yield from stream.text_stream

    async def generate_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Async generation from Anthropic."""
        response = await self.async_client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            **kwargs
        )

        return LLMResponse(
            content=response.content[0].text,
            model=self.model,
            tokens_used={
                'input': response.usage.input_tokens,
                'output': response.usage.output_tokens
            },
            finish_reason=response.stop_reason,
            raw_response=response
        )

    async def stream_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> AsyncIterator[str]:
        """Async stream tokens from Anthropic."""
        async with await self.async_client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            **kwargs
        ) as stream:
            async for text in stream.text_stream:
                yield text

    def get_provider(self) -> LLMProvider:
        """Get Anthropic provider."""
        return LLMProvider.ANTHROPIC

    def get_model(self) -> str:
        """Get model name."""
        return self.model
