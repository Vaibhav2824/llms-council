"""OpenAI API integration for LLMs Council framework.

Supports GPT-3.5, GPT-4, and streaming responses.
"""

import os
from collections.abc import AsyncIterator, Iterator

from llms_council.llm.base_client import LLMClient, LLMMessage, LLMProvider, LLMResponse


class OpenAIClient(LLMClient):
    """OpenAI API client using the openai package."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 30,
        provider: LLMProvider = LLMProvider.OPENAI,
        api_key_env: str = "OPENAI_API_KEY"
    ):
        """Initialize an OpenAI-protocol client.

        Also backs every OpenAI-compatible provider (Groq, Gemini, OpenRouter,
        Ollama) via `base_url` - see `LLMFactory.FREE_PROVIDERS`.

        Args:
            model: Model name (gpt-3.5-turbo, gpt-4, gpt-4-turbo, etc.)
            api_key: API key (falls back to the `api_key_env` environment variable)
            base_url: Custom base URL for API
            timeout: Request timeout in seconds
            provider: Provider reported by `get_provider()`
            api_key_env: Environment variable consulted when `api_key` is omitted
        """
        try:
            from openai import AsyncOpenAI, OpenAI
            self._openai = OpenAI
            self._async_openai = AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package required. Install with: pip install openai"
            ) from exc

        self.model = model
        self.provider = provider
        self.api_key_env = api_key_env
        self.api_key = api_key or os.getenv(api_key_env)
        self.base_url = base_url
        self.timeout = timeout

        if not self.api_key:
            raise ValueError(
                f"API key not provided and {api_key_env} not set"
            )

        # Initialize clients
        self.client = self._openai(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout
        )
        self.async_client = self._async_openai(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Generate a response using OpenAI API."""
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            tokens_used={
                'input': response.usage.prompt_tokens,
                'output': response.usage.completion_tokens
            },
            finish_reason=response.choices[0].finish_reason,
            raw_response=response
        )

    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Chat with OpenAI using message history."""
        api_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            tokens_used={
                'input': response.usage.prompt_tokens,
                'output': response.usage.completion_tokens
            },
            finish_reason=response.choices[0].finish_reason,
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
        """Stream tokens from OpenAI."""
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        with self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        ) as response:
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

    async def generate_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Async generation from OpenAI."""
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        response = await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            tokens_used={
                'input': response.usage.prompt_tokens,
                'output': response.usage.completion_tokens
            },
            finish_reason=response.choices[0].finish_reason,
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
        """Async stream tokens from OpenAI."""
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        async with await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        ) as response:
            async for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

    def get_provider(self) -> LLMProvider:
        """Get the configured provider."""
        return self.provider

    def get_model(self) -> str:
        """Get model name."""
        return self.model
