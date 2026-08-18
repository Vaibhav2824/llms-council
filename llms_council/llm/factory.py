"""LLM factory for easy client initialization."""

import os
from dataclasses import dataclass
from typing import Any

from llms_council.llm.base_client import LLMClient, LLMProvider, MockLLMClient


@dataclass(frozen=True)
class FreeProvider:
    """A provider usable at no cost.

    The cloud entries all speak the OpenAI protocol, so they are served by
    ``OpenAIClient`` with a different ``base_url`` - no per-vendor client needed.
    Ollama is keyless and uses the native ``OllamaClient``.

    Attributes:
        name: Factory name, e.g. ``'groq'``
        base_url: OpenAI-compatible endpoint
        default_model: Model used when the caller does not pass one
        api_key_env: Environment variable holding the key (empty when none needed)
        provider: Provider reported by ``get_provider()``
        signup_url: Where a user obtains a free key
        notes: One-line description of the free offering
    """
    name: str
    base_url: str
    default_model: str
    api_key_env: str
    provider: LLMProvider
    signup_url: str
    notes: str

    @property
    def requires_key(self) -> bool:
        """Whether this provider needs an API key at all."""
        return bool(self.api_key_env)

    @property
    def is_configured(self) -> bool:
        """Whether this provider can be constructed from the current environment."""
        return not self.requires_key or bool(os.getenv(self.api_key_env))


#: Providers that cost nothing to use. Ordered cheapest-and-most-private first:
#: a local Ollama needs no key and no network, the rest are free cloud tiers.
FREE_PROVIDERS: dict[str, FreeProvider] = {
    "ollama": FreeProvider(
        name="ollama",
        base_url="http://localhost:11434",
        default_model="llama3.2",
        api_key_env="",
        provider=LLMProvider.OLLAMA,
        signup_url="https://ollama.com/download",
        notes="Fully local and offline. No key, no rate limit, no data leaves the machine.",
    ),
    "groq": FreeProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
        provider=LLMProvider.GROQ,
        signup_url="https://console.groq.com/keys",
        notes="Free tier with very fast inference on open models.",
    ),
    "gemini": FreeProvider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-2.0-flash",
        api_key_env="GEMINI_API_KEY",
        provider=LLMProvider.GEMINI,
        signup_url="https://aistudio.google.com/apikey",
        notes="Google AI Studio free tier via the OpenAI-compatible endpoint.",
    ),
    "openrouter": FreeProvider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        api_key_env="OPENROUTER_API_KEY",
        provider=LLMProvider.OPENROUTER,
        signup_url="https://openrouter.ai/keys",
        notes="Aggregator exposing many models; ':free' suffixed ones cost nothing.",
    ),
}

#: Order tried by :meth:`LLMFactory.create_free`.
FREE_PROVIDER_ORDER: list[str] = ["ollama", "groq", "gemini", "openrouter"]


class LLMFactory:
    """Factory for creating LLM clients."""

    #: Exposed on the class so callers can introspect the free options.
    FREE_PROVIDERS = FREE_PROVIDERS

    @staticmethod
    def create(
        provider: str,
        **kwargs
    ) -> LLMClient:
        """Create an LLM client.

        Args:
            provider: Provider name. One of 'mock', 'openai', 'anthropic',
                'ollama', 'llama_cpp', 'groq', 'gemini', 'openrouter'.
            **kwargs: Provider-specific arguments

        Returns:
            LLMClient instance

        Raises:
            ValueError: If the provider name is not recognised.

        Example:
            # Paid
            client = LLMFactory.create('openai', model='gpt-4', api_key='sk-...')
            client = LLMFactory.create('anthropic', model='claude-3-opus')

            # Free
            client = LLMFactory.create('groq')          # needs GROQ_API_KEY
            client = LLMFactory.create('gemini')        # needs GEMINI_API_KEY
            client = LLMFactory.create('openrouter')    # needs OPENROUTER_API_KEY
            client = LLMFactory.create('ollama', model='llama3.2')  # no key

            # Mock (for testing)
            client = LLMFactory.create('mock', default_response='Test response')
        """
        provider = provider.lower()

        if provider == 'mock':
            return MockLLMClient(**kwargs)

        elif provider == 'openai':
            from llms_council.llm.openai_client import OpenAIClient
            return OpenAIClient(**kwargs)

        elif provider == 'anthropic':
            from llms_council.llm.anthropic_client import AnthropicClient
            return AnthropicClient(**kwargs)

        elif provider == 'ollama':
            from llms_council.llm.local_client import OllamaClient
            return OllamaClient(**kwargs)

        elif provider == 'llama_cpp':
            from llms_council.llm.local_client import LlamaCppClient
            return LlamaCppClient(**kwargs)

        elif provider in FREE_PROVIDERS:
            return LLMFactory._create_free_provider(FREE_PROVIDERS[provider], **kwargs)

        else:
            supported = "mock, openai, anthropic, ollama, llama_cpp, " + ", ".join(
                sorted(FREE_PROVIDERS)
            )
            raise ValueError(
                f"Unknown provider: {provider}. Supported: {supported}"
            )

    @staticmethod
    def _create_free_provider(spec: FreeProvider, **kwargs) -> LLMClient:
        """Build a client from a free-provider preset.

        Args:
            spec: The preset to apply
            **kwargs: Caller overrides, which win over the preset

        Returns:
            An ``OllamaClient`` for the keyless local provider, otherwise an
            ``OpenAIClient`` pointed at the provider's endpoint.
        """
        kwargs.setdefault("model", spec.default_model)
        kwargs.setdefault("base_url", spec.base_url)

        # Ollama is keyless and ships its own native client, so it does not need
        # the OpenAI SDK (or a placeholder API key) at all.
        if not spec.requires_key:
            from llms_council.llm.local_client import OllamaClient
            return OllamaClient(**kwargs)

        from llms_council.llm.openai_client import OpenAIClient
        kwargs.setdefault("provider", spec.provider)
        kwargs.setdefault("api_key_env", spec.api_key_env)
        return OpenAIClient(**kwargs)

    @staticmethod
    def create_free(prefer: str | None = None, **kwargs) -> LLMClient:
        """Create a client using the first free provider that is usable.

        Tries a local Ollama first (no key, no network), then each free cloud
        tier whose API key is present in the environment.

        Args:
            prefer: Try this free provider first
            **kwargs: Passed through to the chosen client

        Returns:
            LLMClient instance backed by a zero-cost provider.

        Raises:
            RuntimeError: If no free provider is available, listing every option.

        Example:
            client = LLMFactory.create_free()
            client = LLMFactory.create_free(prefer='groq')
        """
        order = list(FREE_PROVIDER_ORDER)
        if prefer:
            prefer = prefer.lower()
            if prefer not in FREE_PROVIDERS:
                raise ValueError(
                    f"Unknown free provider: {prefer}. "
                    f"Available: {', '.join(sorted(FREE_PROVIDERS))}"
                )
            order.remove(prefer)
            order.insert(0, prefer)

        errors: list[str] = []
        for name in order:
            spec = FREE_PROVIDERS[name]
            if not spec.is_configured:
                errors.append(f"{name}: {spec.api_key_env} not set")
                continue
            try:
                return LLMFactory._create_free_provider(spec, **kwargs)
            except Exception as exc:  # noqa: BLE001 - report and try the next one
                errors.append(f"{name}: {type(exc).__name__}: {exc}")

        raise RuntimeError(LLMFactory._free_setup_message(errors))

    @staticmethod
    def _free_setup_message(errors: list[str]) -> str:
        """Build an actionable error listing every way to get a free backend.

        Args:
            errors: Per-provider failure reasons collected during discovery

        Returns:
            A multi-line, copy-pasteable setup message.
        """
        lines = ["No free LLM provider is available. Pick any one of these:", ""]
        for name in FREE_PROVIDER_ORDER:
            spec = FREE_PROVIDERS[name]
            key_hint = (
                f"set {spec.api_key_env}" if spec.requires_key else "no API key needed"
            )
            lines.append(f"  {name:11} {spec.notes}")
            lines.append(f"  {'':11} {key_hint} - {spec.signup_url}")
        if errors:
            lines += ["", "Tried:"] + [f"  - {e}" for e in errors]
        return "\n".join(lines)

    @staticmethod
    def create_from_config(config: dict[str, Any]) -> LLMClient:
        """Create an LLM client from configuration dict.

        Args:
            config: Configuration dictionary with 'provider' and other keys

        Returns:
            LLMClient instance

        Example:
            config = {
                'provider': 'groq',
                'model': 'llama-3.3-70b-versatile',
            }
            client = LLMFactory.create_from_config(config)
        """
        config = config.copy()
        provider = config.pop('provider', 'mock')
        return LLMFactory.create(provider, **config)
