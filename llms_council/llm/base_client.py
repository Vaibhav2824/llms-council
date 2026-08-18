"""Base LLM Client interface and utilities for LLMs Council framework.

Provides abstract interface for LLM providers with pluggable implementations.
"""

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any


class LLMProvider(Enum):
    """Supported LLM providers."""
    MOCK = "mock"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    LLAMA_CPP = "llama_cpp"
    GROQ = "groq"
    GEMINI = "gemini"
    OPENROUTER = "openrouter"


@dataclass
class LLMResponse:
    """Response from an LLM."""
    content: str
    model: str
    tokens_used: dict[str, int] | None = None  # {'input': X, 'output': Y}
    finish_reason: str | None = None
    raw_response: Any | None = None  # Provider-specific response


@dataclass
class LLMMessage:
    """Message for LLM interaction."""
    role: str  # 'system', 'user', 'assistant'
    content: str


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Generate a response from the LLM."""
        pass

    @abstractmethod
    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Chat with the LLM using message history."""
        pass

    @abstractmethod
    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> Iterator[str]:
        """Stream tokens from the LLM."""
        pass

    @abstractmethod
    async def generate_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Async generation from the LLM."""
        pass

    @abstractmethod
    async def stream_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> AsyncIterator[str]:
        """Async stream tokens from the LLM."""
        pass

    @abstractmethod
    def get_provider(self) -> LLMProvider:
        """Get the provider type."""
        pass

    @abstractmethod
    def get_model(self) -> str:
        """Get the model name."""
        pass

    def parse_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        **kwargs
    ) -> dict[str, Any]:
        """Generate a response and parse it as JSON.

        Concrete on the base class so every provider (OpenAI, Anthropic, Ollama,
        Groq, Gemini, OpenRouter, Mock) supports structured agent output without
        reimplementing extraction. Agents read fields with ``.get(key, default)``,
        so an unparseable response degrades to defaults rather than aborting a
        whole council deliberation.

        Args:
            prompt: Main user prompt
            system_prompt: Optional system message
            schema: Optional JSON schema appended to the prompt as a hint
            temperature: Sampling temperature (low by default for structured output)
            max_tokens: Maximum output tokens

        Returns:
            Parsed dictionary, or an empty dict if no JSON could be recovered.
        """
        full_prompt = prompt
        if schema is not None:
            full_prompt = (
                f"{prompt}\n\nRespond with JSON matching this schema:\n"
                f"{json.dumps(schema, indent=2)}"
            )

        json_system = "Respond with valid JSON only. No prose, no markdown fences."
        if system_prompt:
            json_system = f"{system_prompt}\n\n{json_system}"

        response = self.generate(
            prompt=full_prompt,
            system_prompt=json_system,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return extract_json(response.content)


def extract_json(text: str) -> dict[str, Any]:
    """Recover a JSON object from raw LLM text.

    Handles the three shapes models actually emit: bare JSON, JSON wrapped in
    markdown code fences, and JSON embedded in surrounding prose.

    Args:
        text: Raw text from an LLM response

    Returns:
        Parsed dictionary, or an empty dict if nothing parseable is found.
    """
    if not text:
        return {}

    candidates = [text.strip()]

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1).strip())

    # Outermost braces - catches JSON surrounded by explanatory prose.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed

    return {}


class MockLLMClient(LLMClient):
    """Mock LLM client for testing."""

    #: Default structured payload. Covers every key the built-in agents read, so a
    #: full council deliberation runs end-to-end with no API key and no network.
    DEFAULT_JSON_RESPONSE: dict[str, Any] = {
        "reasoning": "Mock reasoning for analysis",
        "conclusion": "Mock conclusion",
        "claims": [],
        "claims_identified": [],
        "verification_results": [],
        "confidence": "moderate",
        "status": "unverified",
        "supporting_docs": [],
        "contradicting_docs": [],
        "counterarguments": ["Mock counterargument"],
        "challenges": [],
        "attack_vectors": [],
        "vulnerabilities_found": [],
        "overall_vulnerability_score": 0.3,
        "uncertainties": [],
        "uncertainty_score": 0.4,
        "sources_of_uncertainty": ["Mock uncertainty source"],
        "epistemic_uncertainty": 0.4,
        "aleatory_uncertainty": 0.2,
        "confidence_intervals": {},
        "assessment_summary": "Mock assessment summary",
        "risk_level": "moderate",
        "recommendations": ["Mock recommendation"],
        "trust_score": 0.5,
        "concerns": [],
    }

    def __init__(
        self,
        model: str = "mock",
        default_response: str = "Mock response",
        json_response: dict[str, Any] | None = None,
    ):
        """Initialize the mock client.

        Args:
            model: Reported model name
            default_response: Text returned by ``generate``/``stream``
            json_response: Overrides merged over :attr:`DEFAULT_JSON_RESPONSE`
        """
        self.model = model
        self.default_response = default_response
        self.json_response = {**self.DEFAULT_JSON_RESPONSE, **(json_response or {})}
        self.call_count = 0

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Generate a mock response."""
        self.call_count += 1
        return LLMResponse(
            content=self.default_response,
            model=self.model,
            tokens_used={'input': len(prompt.split()), 'output': len(self.default_response.split())},
            finish_reason='stop'
        )

    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Chat with mock LLM."""
        self.call_count += 1
        user_msg = next((m.content for m in messages if m.role == 'user'), '')
        return LLMResponse(
            content=f"Mock response to: {user_msg[:50]}",
            model=self.model,
            tokens_used={'input': len(user_msg.split()), 'output': 5},
            finish_reason='stop'
        )

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> Iterator[str]:
        """Stream mock tokens."""
        for word in self.default_response.split():
            yield word + " "

    async def generate_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> LLMResponse:
        """Async mock generation."""
        return self.generate(prompt, system_prompt, temperature, max_tokens, **kwargs)

    async def stream_async(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> AsyncIterator[str]:
        """Async mock stream."""
        for token in self.stream(prompt, system_prompt, temperature, max_tokens, **kwargs):
            yield token

    def get_provider(self) -> LLMProvider:
        """Get mock provider."""
        return LLMProvider.MOCK

    def get_model(self) -> str:
        """Get model name."""
        return self.model

    def parse_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        **kwargs
    ) -> dict[str, Any]:
        """Return the configured mock payload without invoking any model."""
        self.call_count += 1
        return dict(self.json_response)
