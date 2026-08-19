"""Local LLM support for LLMs Council framework.

Supports Ollama and llama.cpp for running models locally.
"""

import os
from collections.abc import AsyncIterator, Iterator

from llms_council.llm.base_client import LLMClient, LLMMessage, LLMProvider, LLMResponse

# `requests` is an optional dependency: importing this module must not fail when
# it is absent, otherwise `llms_council.llm` (and MockLLMClient) become unimportable.
try:
    import requests
except ImportError:  # pragma: no cover - exercised only in minimal installs
    requests = None

_REQUESTS_HINT = (
    "The 'requests' package is required for local LLM clients. "
    "Install it with: pip install llms-council[local]"
)


def _require_requests() -> None:
    """Raise an actionable ImportError if the optional `requests` dep is missing."""
    if requests is None:
        raise ImportError(_REQUESTS_HINT)


class OllamaClient(LLMClient):
    """Ollama local LLM client."""

    def __init__(
        self,
        model: str = "llama2",
        base_url: str = "http://localhost:11434",
        timeout: int = 300
    ):
        """Initialize Ollama client.

        Args:
            model: Model name (llama2, mistral, neural-chat, etc.)
            base_url: Ollama API base URL
            timeout: Request timeout in seconds (local models may be slow)
        """
        _require_requests()
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

        # Verify Ollama is running
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                raise ConnectionError(f"Ollama not responding: {response.status_code}")
        except requests.ConnectionError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running: ollama serve"
            ) from exc

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Generate a response using Ollama."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    **kwargs.pop("options", {}),
                },
                **kwargs
            },
            timeout=self.timeout
        )
        response.raise_for_status()

        data = response.json()
        return LLMResponse(
            content=data.get("response", ""),
            model=self.model,
            tokens_used={
                'input': data.get("prompt_eval_count", 0),
                'output': data.get("eval_count", 0)
            },
            finish_reason="stop",
            raw_response=data
        )

    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Chat with Ollama using message history."""
        api_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": api_messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    **kwargs.pop("options", {}),
                },
                **kwargs
            },
            timeout=self.timeout
        )
        response.raise_for_status()

        data = response.json()
        return LLMResponse(
            content=data["message"]["content"],
            model=self.model,
            tokens_used={
                'input': data.get("prompt_eval_count", 0),
                'output': data.get("eval_count", 0)
            },
            finish_reason="stop",
            raw_response=data
        )

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> Iterator[str]:
        """Stream tokens from Ollama."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": True,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    **kwargs.pop("options", {}),
                },
                **kwargs
            },
            timeout=self.timeout,
            stream=True
        )
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                import json
                data = json.loads(line)
                if "response" in data:
                    yield data["response"]

    async def generate_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Async generation from Ollama."""
        # Ollama doesn't support async, so we run in executor
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.generate,
            prompt,
            system_prompt,
            temperature,
            max_tokens
        )

    async def stream_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> AsyncIterator[str]:
        """Async stream from Ollama."""
        for token in self.stream(prompt, system_prompt, temperature, max_tokens, **kwargs):
            yield token

    def get_provider(self) -> LLMProvider:
        """Get Ollama provider."""
        return LLMProvider.OLLAMA

    def get_model(self) -> str:
        """Get model name."""
        return self.model


class LlamaCppClient(LLMClient):
    """Llama.cpp local LLM client."""

    def __init__(
        self,
        model_path: str,
        base_url: str = "http://localhost:8000",
        timeout: int = 300,
        n_gpu_layers: int = -1
    ):
        """Initialize llama.cpp client.

        Args:
            model_path: Path to GGUF model file
            base_url: llama.cpp server base URL
            timeout: Request timeout in seconds
            n_gpu_layers: Number of GPU layers (-1 for all)
        """
        _require_requests()
        self.model_path = model_path
        self.model = os.path.basename(model_path)
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.n_gpu_layers = n_gpu_layers

        # Verify server is running
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code != 200:
                raise ConnectionError(f"llama.cpp server not responding: {response.status_code}")
        except requests.ConnectionError as exc:
            raise ConnectionError(
                f"Cannot connect to llama.cpp at {self.base_url}. "
                "Make sure server is running: llama-cpp-python --model <model.gguf>"
            ) from exc

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Generate a response using llama.cpp."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        response = requests.post(
            f"{self.base_url}/v1/completions",
            json={
                "prompt": full_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                **kwargs
            },
            timeout=self.timeout
        )
        response.raise_for_status()

        data = response.json()
        return LLMResponse(
            content=data["choices"][0]["text"],
            model=self.model,
            tokens_used={
                'input': data.get("usage", {}).get("prompt_tokens", 0),
                'output': data.get("usage", {}).get("completion_tokens", 0)
            },
            finish_reason=data["choices"][0].get("finish_reason", "stop"),
            raw_response=data
        )

    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Chat with llama.cpp using message history."""
        api_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "messages": api_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                **kwargs
            },
            timeout=self.timeout
        )
        response.raise_for_status()

        data = response.json()
        return LLMResponse(
            content=data["choices"][0]["message"]["content"],
            model=self.model,
            tokens_used={
                'input': data.get("usage", {}).get("prompt_tokens", 0),
                'output': data.get("usage", {}).get("completion_tokens", 0)
            },
            finish_reason=data["choices"][0].get("finish_reason", "stop"),
            raw_response=data
        )

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> Iterator[str]:
        """Stream tokens from llama.cpp."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        response = requests.post(
            f"{self.base_url}/v1/completions",
            json={
                "prompt": full_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                **kwargs
            },
            timeout=self.timeout,
            stream=True
        )
        response.raise_for_status()

        for line in response.iter_lines():
            if line and line.startswith(b"data: "):
                import json
                try:
                    data = json.loads(line[6:])
                    if data["choices"]:
                        yield data["choices"][0].get("text", "")
                except json.JSONDecodeError:
                    continue

    async def generate_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Async generation from llama.cpp."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.generate,
            prompt,
            system_prompt,
            temperature,
            max_tokens
        )

    async def stream_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> AsyncIterator[str]:
        """Async stream from llama.cpp."""
        for token in self.stream(prompt, system_prompt, temperature, max_tokens, **kwargs):
            yield token

    def get_provider(self) -> LLMProvider:
        """Get llama.cpp provider."""
        return LLMProvider.LLAMA_CPP

    def get_model(self) -> str:
        """Get model name."""
        return self.model
