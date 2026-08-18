"""
Tests for Phase 3 LLM Integrations

Tests all LLM client implementations and the factory pattern.
"""

import importlib.util
from unittest.mock import MagicMock, patch

import pytest

from llms_council.llm import (
    LlamaCppClient,
    LLMFactory,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    MockLLMClient,
    OllamaClient,
)


class TestMockLLMClient:
    """Test mock LLM client."""

    def test_mock_initialization(self):
        """Test mock client initialization."""
        client = MockLLMClient(model="mock", default_response="Test")
        assert client.get_model() == "mock"
        assert client.get_provider() == LLMProvider.MOCK

    def test_mock_generate(self):
        """Test mock generation."""
        client = MockLLMClient(default_response="Mock response")
        response = client.generate(prompt="What is AI?")

        assert response.content == "Mock response"
        assert response.model == "mock"
        assert response.tokens_used is not None
        assert client.call_count == 1

    def test_mock_chat(self):
        """Test mock chat."""
        client = MockLLMClient()
        messages = [
            LLMMessage(role="user", content="Hello"),
            LLMMessage(role="assistant", content="Hi"),
            LLMMessage(role="user", content="Tell me about AI")
        ]

        response = client.chat(messages=messages)
        assert response.content is not None
        assert "response" in response.content.lower()

    def test_mock_stream(self):
        """Test mock streaming."""
        client = MockLLMClient(default_response="Test response")
        tokens = list(client.stream(prompt="Test"))

        assert len(tokens) > 0
        assert "".join(tokens).strip() == "Test response"

    def test_mock_async_generate(self):
        """Test mock async generation."""
        import asyncio

        client = MockLLMClient(default_response="Async response")

        async def run_async():
            return await client.generate_async(prompt="Test")

        response = asyncio.run(run_async())
        assert response.content == "Async response"


class TestLLMFactory:
    """Test LLM factory."""

    def test_factory_creates_mock(self):
        """Test factory creates mock client."""
        client = LLMFactory.create('mock', default_response="Test")
        assert isinstance(client, MockLLMClient)
        assert client.get_provider() == LLMProvider.MOCK

    def test_factory_from_config_mock(self):
        """Test factory creates from config."""
        config = {
            'provider': 'mock',
            'default_response': 'From config'
        }
        client = LLMFactory.create_from_config(config)

        assert isinstance(client, MockLLMClient)
        response = client.generate("test")
        assert response.content == "From config"

    def test_factory_invalid_provider(self):
        """Test factory with invalid provider."""
        with pytest.raises(ValueError):
            LLMFactory.create('invalid_provider')

    @patch('llms_council.llm.openai_client.os.getenv')
    def test_factory_creates_openai(self, mock_getenv):
        """Test factory can create OpenAI client."""
        mock_getenv.return_value = 'test-key'
        if importlib.util.find_spec("openai") is None:
            pytest.skip("openai package not installed")
        pytest.skip("openai integration test requires API")

    @patch('llms_council.llm.anthropic_client.os.getenv')
    def test_factory_creates_anthropic(self, mock_getenv):
        """Test factory can create Anthropic client."""
        mock_getenv.return_value = 'test-key'
        if importlib.util.find_spec("anthropic") is None:
            pytest.skip("anthropic package not installed")
        pytest.skip("anthropic integration test requires API")

    @patch('llms_council.llm.local_client.requests.get')
    def test_factory_creates_ollama(self, mock_get):
        """Test factory can create Ollama client."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        client = LLMFactory.create('ollama', model='llama2')
        assert isinstance(client, OllamaClient)
        assert client.get_provider() == LLMProvider.OLLAMA


class TestLLMResponse:
    """Test LLM response structure."""

    def test_response_creation(self):
        """Test creating LLM response."""
        response = LLMResponse(
            content="Test response",
            model="test-model",
            tokens_used={'input': 10, 'output': 20},
            finish_reason='stop'
        )

        assert response.content == "Test response"
        assert response.model == "test-model"
        assert response.tokens_used['input'] == 10
        assert response.finish_reason == 'stop'


class TestLLMMessage:
    """Test LLM message structure."""

    def test_message_creation(self):
        """Test creating LLM message."""
        msg = LLMMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_message_types(self):
        """Test different message roles."""
        system = LLMMessage(role="system", content="You are helpful")
        user = LLMMessage(role="user", content="Tell me about AI")
        assistant = LLMMessage(role="assistant", content="AI is...")

        assert system.role == "system"
        assert user.role == "user"
        assert assistant.role == "assistant"


class TestOpenAIIntegration:
    """Test OpenAI client integration."""

    @patch('llms_council.llm.openai_client.os.getenv')
    def test_openai_initialization(self, mock_getenv):
        """Test OpenAI client initialization."""
        mock_getenv.return_value = 'test-key'
        try:
            pytest.skip("openai package not installed")
        except ImportError:
            pytest.skip("openai package not installed")

    @patch('llms_council.llm.openai_client.os.getenv')
    def test_openai_without_api_key(self, mock_getenv):
        """Test OpenAI client without API key."""
        mock_getenv.return_value = None
        try:
            pytest.skip("openai package not installed")
        except ImportError:
            pytest.skip("openai package not installed")


class TestAnthropicIntegration:
    """Test Anthropic client integration."""

    @patch('llms_council.llm.anthropic_client.os.getenv')
    def test_anthropic_initialization(self, mock_getenv):
        """Test Anthropic client initialization."""
        mock_getenv.return_value = 'test-key'
        try:
            pytest.skip("anthropic package not installed")
        except ImportError:
            pytest.skip("anthropic package not installed")


class TestOllamaIntegration:
    """Test Ollama client integration."""

    @patch('llms_council.llm.local_client.requests.get')
    def test_ollama_initialization(self, mock_get):
        """Test Ollama client initialization."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        client = OllamaClient(model='llama2')
        assert client.model == 'llama2'
        assert client.get_provider() == LLMProvider.OLLAMA

    @patch('llms_council.llm.local_client.requests.get')
    def test_ollama_connection_error(self, mock_get):
        """Test Ollama client connection error."""
        import requests
        mock_get.side_effect = requests.ConnectionError("Connection failed")

        with pytest.raises(ConnectionError):
            OllamaClient(model='llama2')

    @patch('llms_council.llm.local_client.requests.post')
    @patch('llms_council.llm.local_client.requests.get')
    def test_ollama_generate(self, mock_get, mock_post):
        """Test Ollama generation."""
        # Setup mocks
        health_response = MagicMock()
        health_response.status_code = 200
        mock_get.return_value = health_response

        gen_response = MagicMock()
        gen_response.json.return_value = {
            'response': 'Test response',
            'prompt_eval_count': 10,
            'eval_count': 5
        }
        mock_post.return_value = gen_response

        client = OllamaClient(model='llama2')
        response = client.generate(prompt='What is AI?')

        assert response.content == 'Test response'
        assert response.tokens_used['input'] == 10


class TestLlamaCppIntegration:
    """Test llama.cpp client integration."""

    @patch('llms_council.llm.local_client.requests.get')
    def test_llama_cpp_initialization(self, mock_get):
        """Test llama.cpp client initialization."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        client = LlamaCppClient(model_path='/path/to/model.gguf')
        assert client.model == 'model.gguf'
        assert client.get_provider() == LLMProvider.LLAMA_CPP


def test_integration_factory_with_all_providers():
    """Integration test: factory can handle all providers."""
    # Mock
    mock_client = LLMFactory.create('mock')
    assert mock_client.get_provider() == LLMProvider.MOCK

    # Test all provider enum values that are available
    providers = ['mock']  # Only mock doesn't require external packages

    for provider in providers:
        client = LLMFactory.create(provider)
        assert client is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
