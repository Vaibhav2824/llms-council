"""Tests for the zero-cost provider presets.

No network calls: the OpenAI SDK constructor is stubbed so these run offline.
"""

import pytest

from llms_council.llm import FREE_PROVIDERS, LLMFactory, LLMProvider
from llms_council.llm.factory import FREE_PROVIDER_ORDER, FreeProvider


class TestFreeProviderRegistry:
    """The registry itself must stay coherent."""

    def test_expected_providers_present(self):
        assert set(FREE_PROVIDERS) == {"ollama", "groq", "gemini", "openrouter"}

    def test_order_covers_every_provider(self):
        assert set(FREE_PROVIDER_ORDER) == set(FREE_PROVIDERS)

    @pytest.mark.parametrize("name", sorted(FREE_PROVIDERS))
    def test_entries_are_well_formed(self, name):
        spec = FREE_PROVIDERS[name]

        assert isinstance(spec, FreeProvider)
        assert spec.name == name
        assert spec.base_url.startswith("http")
        assert spec.default_model
        assert spec.signup_url.startswith("https://")
        assert isinstance(spec.provider, LLMProvider)

    def test_only_ollama_is_keyless(self):
        keyless = {n for n, s in FREE_PROVIDERS.items() if not s.requires_key}

        assert keyless == {"ollama"}

    def test_is_configured_follows_environment(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        assert FREE_PROVIDERS["groq"].is_configured is False

        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        assert FREE_PROVIDERS["groq"].is_configured is True

    def test_keyless_provider_always_configured(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        assert FREE_PROVIDERS["ollama"].is_configured is True


@pytest.fixture
def stub_openai(monkeypatch):
    """Replace the OpenAI SDK so no key or network is required."""
    openai = pytest.importorskip("openai")

    class _StubClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(openai, "OpenAI", _StubClient)
    monkeypatch.setattr(openai, "AsyncOpenAI", _StubClient)
    return _StubClient


class TestFreeProviderCreation:
    """`create` must accept every free name and apply its preset."""

    @pytest.mark.parametrize(
        "name", [n for n in sorted(FREE_PROVIDERS) if FREE_PROVIDERS[n].requires_key]
    )
    def test_create_applies_preset(self, name, stub_openai, monkeypatch):
        spec = FREE_PROVIDERS[name]
        if spec.requires_key:
            monkeypatch.setenv(spec.api_key_env, "test-key")

        client = LLMFactory.create(name)

        assert client.base_url == spec.base_url
        assert client.get_model() == spec.default_model
        assert client.get_provider() is spec.provider

    def test_explicit_model_overrides_preset(self, stub_openai, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMFactory.create("groq", model="custom-model")

        assert client.get_model() == "custom-model"

    def test_missing_key_is_reported_clearly(self, stub_openai, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            LLMFactory.create("groq")

    def test_unknown_provider_lists_free_options(self):
        with pytest.raises(ValueError, match="groq"):
            LLMFactory.create("not-a-provider")


class TestCreateFree:
    """`create_free` is the one-liner that makes zero-cost usage practical."""

    def test_prefers_requested_provider(self, stub_openai, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")

        client = LLMFactory.create_free(prefer="gemini")

        assert client.get_provider() is LLMProvider.GEMINI

    def test_falls_through_to_configured_provider(self, stub_openai, monkeypatch):
        # Ollama comes first but is unreachable here, so discovery must continue.
        monkeypatch.setattr(
            LLMFactory,
            "_create_free_provider",
            staticmethod(_only_allow("groq", stub_openai)),
        )
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMFactory.create_free()

        assert client.get_provider() is LLMProvider.GROQ

    def test_unknown_preference_rejected(self):
        with pytest.raises(ValueError, match="Unknown free provider"):
            LLMFactory.create_free(prefer="not-a-provider")

    def test_error_lists_every_setup_option(self, monkeypatch):
        for spec in FREE_PROVIDERS.values():
            if spec.requires_key:
                monkeypatch.delenv(spec.api_key_env, raising=False)
        monkeypatch.setattr(
            LLMFactory,
            "_create_free_provider",
            staticmethod(_always_fail),
        )

        with pytest.raises(RuntimeError) as excinfo:
            LLMFactory.create_free()

        message = str(excinfo.value)
        for name, spec in FREE_PROVIDERS.items():
            assert name in message
            assert spec.signup_url in message


def _always_fail(spec, **kwargs):
    """Simulate every provider being unreachable."""
    raise ConnectionError(f"{spec.name} unreachable")


def _only_allow(allowed, stub_client):
    """Build a `_create_free_provider` stub that succeeds for one provider only."""
    real = LLMFactory._create_free_provider

    def _factory(spec, **kwargs):
        if spec.name != allowed:
            raise ConnectionError(f"{spec.name} unreachable")
        return real(spec, **kwargs)

    return _factory
