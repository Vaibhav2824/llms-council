"""
Phase 3: LLM Integrations Example

Demonstrates usage of different LLM providers:
- OpenAI (GPT-3.5, GPT-4)
- Anthropic (Claude 3)
- Local LLMs (Ollama, llama.cpp)
- Mock (for testing)
"""

from llms_council.llm import LLMFactory, LLMMessage, MockLLMClient


def example_1_mock_client():
    """Example 1: Mock LLM (for testing)"""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Mock LLM Client (Testing)")
    print("=" * 70)

    # Create mock client
    client = MockLLMClient(
        model="mock",
        default_response="This is a mock response for testing."
    )
    print("\n[+] Created mock client")

    # Generate response
    response = client.generate(
        prompt="What is artificial intelligence?",
        system_prompt="You are a helpful AI assistant."
    )
    print("[+] Generated response:")
    print(f"    Model: {response.model}")
    print(f"    Content: {response.content[:60]}...")
    print(f"    Tokens: {response.tokens_used}")

    # Chat with history
    messages = [
        LLMMessage(role="system", content="You are a helpful assistant."),
        LLMMessage(role="user", content="Hello!"),
        LLMMessage(role="assistant", content="Hello! How can I help?"),
        LLMMessage(role="user", content="Tell me about AI.")
    ]

    response = client.chat(messages=messages)
    print("\n[+] Chat response:")
    print(f"    {response.content}")

    # Stream tokens
    print("\n[+] Streaming tokens:")
    tokens = list(client.stream(prompt="Explain AI briefly:"))
    print(f"    {''.join(tokens)}")


def example_2_factory_pattern():
    """Example 2: Using LLMFactory for easy initialization"""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: LLMFactory Pattern")
    print("=" * 70)

    # Create mock client using factory
    print("\n[+] Creating client with factory pattern:")

    # Mock client
    mock_client = LLMFactory.create('mock', default_response="Mock response")
    print(f"    - Mock client: {mock_client.get_provider()} / {mock_client.get_model()}")

    # Configuration-based creation
    config = {
        'provider': 'mock',
        'default_response': 'Testing factory'
    }
    client = LLMFactory.create_from_config(config)
    print(f"    - From config: {client.get_provider()}")

    response = client.generate("Test prompt")
    print(f"    - Response: {response.content}")


def example_3_openai_setup():
    """Example 3: OpenAI Integration (setup guide)"""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: OpenAI Integration (Setup Guide)")
    print("=" * 70)

    print("""
[+] OpenAI Setup:

1. Install openai package:
   pip install openai

2. Set API key:
   export OPENAI_API_KEY='sk-...'
   # or pass api_key parameter

3. Create client:
   from llms_council.llm import OpenAIClient

   client = OpenAIClient(
       model='gpt-4',
       api_key='sk-...'  # or use OPENAI_API_KEY env var
   )

4. Use client:
   response = client.generate(
       prompt='What is AI?',
       system_prompt='You are a helpful assistant.',
       temperature=0.7,
       max_tokens=2000
   )

   # Stream tokens
   for token in client.stream(prompt='Explain AI:'):
       print(token, end='')

   # Chat with history
   messages = [
       LLMMessage(role='user', content='Hello'),
       LLMMessage(role='assistant', content='Hi there!'),
       LLMMessage(role='user', content='Tell me about AI')
   ]
   response = client.chat(messages=messages)

5. Async usage:
   response = await client.generate_async(prompt='...')
   async for token in client.stream_async(prompt='...'):
       print(token, end='')

[+] Supported Models:
   - gpt-3.5-turbo
   - gpt-4
   - gpt-4-turbo
   - gpt-4o
""")


def example_4_anthropic_setup():
    """Example 4: Anthropic Integration (setup guide)"""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Anthropic Integration (Setup Guide)")
    print("=" * 70)

    print("""
[+] Anthropic Setup:

1. Install anthropic package:
   pip install anthropic

2. Set API key:
   export ANTHROPIC_API_KEY='sk-ant-...'
   # or pass api_key parameter

3. Create client:
   from llms_council.llm import AnthropicClient

   client = AnthropicClient(
       model='claude-3-sonnet-20240229',
       api_key='sk-ant-...'  # or use ANTHROPIC_API_KEY env var
   )

4. Use client:
   response = client.generate(
       prompt='What is AI?',
       system_prompt='You are a helpful assistant.',
       temperature=0.7,
       max_tokens=2000
   )

   # Stream tokens
   for token in client.stream(prompt='Explain AI:'):
       print(token, end='')

   # Chat with history
   messages = [
       LLMMessage(role='user', content='Hello'),
       LLMMessage(role='assistant', content='Hi there!'),
       LLMMessage(role='user', content='Tell me about AI')
   ]
   response = client.chat(messages=messages)

5. Async usage:
   response = await client.generate_async(prompt='...')
   async for token in client.stream_async(prompt='...'):
       print(token, end='')

[+] Supported Models:
   - claude-3-opus-20240229
   - claude-3-sonnet-20240229
   - claude-3-haiku-20240307
""")


def example_5_ollama_setup():
    """Example 5: Ollama Integration (local LLMs)"""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Ollama Integration (Local LLMs)")
    print("=" * 70)

    print("""
[+] Ollama Setup:

1. Install Ollama:
   https://ollama.ai/

2. Start Ollama server:
   ollama serve

3. Pull a model:
   ollama pull llama2
   ollama pull mistral
   ollama pull neural-chat

4. Create client:
   from llms_council.llm import OllamaClient

   client = OllamaClient(
       model='llama2',
       base_url='http://localhost:11434'
   )

5. Use client:
   response = client.generate(
       prompt='What is AI?',
       system_prompt='You are a helpful assistant.',
       temperature=0.7,
       max_tokens=2000
   )

   # Stream tokens
   for token in client.stream(prompt='Explain AI:'):
       print(token, end='')

[+] Available Models:
   ollama pull llama2          # Llama 2 7B
   ollama pull mistral         # Mistral 7B
   ollama pull neural-chat     # Neural Chat
   ollama pull dolphin-mixtral # Dolphin Mixtral
   ollama pull orca            # Orca
   # See https://ollama.ai/library

[+] Performance Tips:
   - Use GPU: Requires CUDA/Metal support
   - Increase context window: temperature, num_predict
   - Set higher timeout for longer responses (default 300s)
""")


def example_6_llama_cpp_setup():
    """Example 6: llama.cpp Integration (optimized local inference)"""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: llama.cpp Integration (Optimized Local Inference)")
    print("=" * 70)

    print("""
[+] llama.cpp Setup:

1. Install llama-cpp-python:
   pip install llama-cpp-python

2. Download a GGUF model:
   # From Hugging Face: https://huggingface.co/models?sort=trending
   # Example: TheBloke/Mistral-7B-Instruct-v0.1-GGUF

3. Start llama.cpp server:
   python -m llama_cpp.server \\
       --model /path/to/model.gguf \\
       --port 8000

4. Create client:
   from llms_council.llm import LlamaCppClient

   client = LlamaCppClient(
       model_path='/path/to/model.gguf',
       base_url='http://localhost:8000',
       n_gpu_layers=-1  # Use all GPU layers if available
   )

5. Use client:
   response = client.generate(
       prompt='What is AI?',
       system_prompt='You are a helpful assistant.',
       temperature=0.7,
       max_tokens=2000
   )

   # Stream tokens
   for token in client.stream(prompt='Explain AI:'):
       print(token, end='')

[+] Recommended Models (GGUF):
   - Mistral-7B-Instruct
   - Neural-Chat-7B
   - Orca-Mini
   - Phi-2
   - Zephyr-7B

[+] Performance Optimization:
   - n_gpu_layers=-1: Use all GPU layers
   - Lower max_tokens: Faster inference
   - Adjust context window: temperature parameter
   - Use quantized models (GGUF q4, q5) for speed
""")


def example_7_integration_with_council():
    """Example 7: Using LLM clients with Council"""
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Integration with LLMs Council Framework")
    print("=" * 70)

    print("""
[+] Integration Pattern:

1. Update configuration:
   from llms_council.config import FrameworkConfig

   config = FrameworkConfig()
   config.llm.model = 'gpt-4'
   config.llm.temperature = 0.7
   config.llm.max_tokens = 2000

2. Create LLM client from config:
   from llms_council.llm import LLMFactory

   llm_config = {
       'provider': 'openai',
       'model': config.llm.model,
       'api_key': 'sk-...'
   }
   client = LLMFactory.create_from_config(llm_config)

3. Use with agents:
   from llms_council.agents import GeneratorAgent

   agent = GeneratorAgent(llm_client=client)
   response = agent.run(query="Your question here")

4. Use with council:
   from llms_council.orchestrator import Council

   council = Council(
       agents=[agent1, agent2, agent3, ...],
       llm_client=client
   )
   result = council.run(query="Your question here")

5. Track performance:
   from llms_council.metrics import get_tracker, track_performance

   @track_performance(get_tracker())
   def run_council_query(query):
       return council.run(query=query)

   result = run_council_query("What is AI?")
   report = get_tracker().get_report()
   print(f"Avg latency: {report.avg_duration:.3f}s")

6. Add logging:
   from llms_council.logging_module import get_logger

   logger = get_logger()
   logger.push_context("council_execution")

   logger.info(f"Running council on: {query}")
   result = council.run(query=query)

   logger.info(f"Council decision: {result.decision}")
   logger.pop_context()

7. Handle rate limits:
   from llms_council.rate_limiting import RateLimiter, with_rate_limit

   limiter = RateLimiter(requests_per_minute=60)

   @with_rate_limit(limiter=limiter, mode='wait')
   def council_query(query):
       return council.run(query=query)

   # Will wait if rate limit exceeded
   result = council_query("Your question")

8. Cache results:
   from llms_council.caching import Cache, with_cache

   cache = Cache()

   @with_cache(cache=cache)
   def cached_council_run(query):
       return council.run(query=query)

   # First call: cache miss, runs full council
   result1 = cached_council_run("AI definition")

   # Second call: cache hit, returns cached result
   result2 = cached_council_run("AI definition")
""")


def main():
    """Run all examples."""
    print("\n")
    print("=" * 70)
    print("PHASE 3: LLM Integrations Examples")
    print("OpenAI, Anthropic, Ollama, llama.cpp")
    print("=" * 70)

    # Run examples
    example_1_mock_client()
    example_2_factory_pattern()
    example_3_openai_setup()
    example_4_anthropic_setup()
    example_5_ollama_setup()
    example_6_llama_cpp_setup()
    example_7_integration_with_council()

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
[+] LLM Integration Features:

1. Unified Interface
   - Single API for all providers
   - Easy switching between models
   - Consistent response format

2. Multiple Providers
   - OpenAI (GPT-3.5, GPT-4)
   - Anthropic (Claude 3)
   - Ollama (Local LLMs)
   - llama.cpp (Optimized local inference)
   - Mock (for testing)

3. Streaming Support
   - Token-by-token streaming
   - Async streaming for I/O efficiency
   - Progress feedback

4. Chat Support
   - Message history
   - System prompts
   - Multi-turn conversations

5. Factory Pattern
   - Easy client creation
   - Configuration-based initialization
   - Provider abstraction

6. Integration
   - Works seamlessly with agents
   - Rate limiting support
   - Caching layer
   - Performance tracking
   - Structured logging

[+] Next Steps:

1. Install desired provider:
   pip install openai          # For OpenAI
   pip install anthropic       # For Anthropic
   # Ollama: Download from ollama.ai
   pip install llama-cpp-python # For llama.cpp

2. Set up API keys or servers

3. Create client:
   client = LLMFactory.create('openai', model='gpt-4')
   # or
   client = LLMFactory.create('ollama', model='llama2')

4. Use in council:
   council = Council(agents=[...], llm_client=client)
   result = council.run(query="Your question")

[COMPLETE] Phase 3 LLM Integrations demonstrated!
""")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
