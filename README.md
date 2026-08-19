# LLMs Council

[![CI](https://github.com/Vaibhav2824/llms-council/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaibhav2824/llms-council/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A research-grade, multi-agent LLM governance framework for trust assessment and risk evaluation.

**Zero required dependencies. Runs free** — on a local model with no API key, or on a free cloud tier.

## Overview

LLMs Council implements a structured deliberation system with five specialized agents, each with a distinct epistemic role:

- **Generator**: Creates initial content/responses
- **Fact Auditor**: Verifies factual accuracy and identifies contradictions
- **Adversary**: Challenges claims and finds vulnerabilities
- **Uncertainty Estimator**: Quantifies confidence levels and uncertainty sources
- **Judge**: Synthesizes all inputs and produces a risk assessment

**Key principle**: Agents deliberate with structured reasoning, they don't vote. The goal is **trust and risk evaluation**, not accuracy optimization.

## Install

```bash
pip install git+https://github.com/Vaibhav2824/llms-council.git
```

Pin a release:

```bash
pip install git+https://github.com/Vaibhav2824/llms-council.git@v0.1.0
```

The core install pulls in **nothing**. Add only the provider you want:

| Extra | Installs | Use for |
|-------|----------|---------|
| _(none)_ | — | Core framework + `MockLLMClient` |
| `[local]` | `requests` | Ollama, llama.cpp — free, offline |
| `[openai]` | `openai` | OpenAI **and** Groq / Gemini / OpenRouter |
| `[anthropic]` | `anthropic` | Claude |
| `[free]` | `requests`, `openai` | Every zero-cost provider |
| `[all]` | all of the above | Everything |

```bash
pip install "llms-council[free] @ git+https://github.com/Vaibhav2824/llms-council.git"
```

## Run it for free

Every provider below costs nothing. `create_free()` picks the first one available:

```python
from llms_council.llm import LLMFactory

llm = LLMFactory.create_free()   # tries Ollama, then Groq, Gemini, OpenRouter
```

| Provider | Cost | Setup |
|----------|------|-------|
| **Ollama** | Free, local, offline | [Install Ollama](https://ollama.com/download), then `ollama pull llama3.2` — no API key |
| **Groq** | Free tier | Set `GROQ_API_KEY` from [console.groq.com/keys](https://console.groq.com/keys) |
| **Gemini** | Free tier | Set `GEMINI_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| **OpenRouter** | Free models | Set `OPENROUTER_API_KEY` from [openrouter.ai/keys](https://openrouter.ai/keys) |

If none is configured, `create_free()` raises an error listing all four with signup links.

The Ollama path is verified end-to-end: `ollama pull llama3.2`, then run the example below — a full five-agent deliberation with no API key, no network, and no cost.

Pick one explicitly:

```python
llm = LLMFactory.create_free(prefer="groq")
llm = LLMFactory.create("gemini", model="gemini-2.0-flash")
llm = LLMFactory.create("ollama", model="mistral")
```

> Free-tier model names change over time. Pass `model=` to override any default.

Run the bundled example:

```bash
python examples/free_council.py "Should we deploy this model to production?"
```

## Quick Start

```python
from llms_council.orchestrator import Council
from llms_council.agents.implementations import (
    GeneratorAgent, FactAuditorAgent, AdversaryAgent,
    UncertaintyEstimatorAgent, JudgeAgent,
)
from llms_council.agents.types import AgentRole
from llms_council.llm import LLMFactory

llm = LLMFactory.create_free()        # or LLMFactory.create('mock') for tests
council = Council()

council.register_agents([
    GeneratorAgent(llm),
    FactAuditorAgent(llm),
    AdversaryAgent(llm),
    UncertaintyEstimatorAgent(llm),
    JudgeAgent(llm),
])

session = council.deliberate("What are the risks of autonomous AI systems?")

for role, output in session.outputs.items():
    print(f"{role.value}: {output.reasoning}")

judge = session.outputs[AgentRole.JUDGE]
print(judge.risk_level, judge.trust_score)

data = session.get_summary()          # JSON-serializable
```

## Project Structure

```
llms_council/
├── agents/
│   ├── base.py                     # Abstract Agent interface
│   ├── types.py                    # Output dataclasses + ConfidenceLevel
│   └── implementations/            # The five council agents
│       ├── generator.py
│       ├── fact_auditor.py
│       ├── adversary.py
│       ├── uncertainty_estimator.py
│       └── judge.py
├── orchestrator/
│   └── council.py                  # Council orchestration and sessions
├── llm/
│   ├── base_client.py              # LLMClient ABC, LLMResponse, MockLLMClient
│   ├── factory.py                  # LLMFactory + free-provider registry
│   ├── openai_client.py            # OpenAI protocol (also Groq/Gemini/OpenRouter)
│   ├── anthropic_client.py         # Claude
│   └── local_client.py             # Ollama, llama.cpp
├── verification/                   # Claim decomposition, evidence, verification
├── config/                         # YAML/JSON config with env overrides
├── caching.py                      # Response caching
├── metrics.py                      # Performance metrics
├── rate_limiting.py                # Request throttling
├── resilience.py                   # Retries and error handling
└── logging_module.py               # Structured logging
```

## Core Concepts

### Agent Interface

All agents inherit from `Agent` and implement:

```python
def deliberate(self, context: dict[str, Any]) -> AgentOutput:
    """Perform agent's deliberation on given context."""
```

The `context` dict contains `"query"` (the original question) plus prior agent outputs keyed by role, so downstream agents see upstream reasoning.

### Output Types

| Output | Key fields |
|--------|-----------|
| `GeneratorOutput` | `content`, `generation_parameters` |
| `FactAuditOutput` | `claims_identified`, `verification_results`, `confidence` |
| `AdversaryOutput` | `counterarguments`, `vulnerabilities_found`, `attack_vectors` |
| `UncertaintyEstimate` | `uncertainty_score`, `aleatory_uncertainty`, `epistemic_uncertainty` |
| `JudgeOutput` | `risk_level`, `trust_score`, `recommendations` |

### Structured Output

`LLMClient.parse_json()` is implemented once on the base class, so **every** provider supports structured agent output. It tolerates the shapes models actually emit — bare JSON, fenced code blocks, and JSON buried in prose — and degrades to field defaults rather than aborting a deliberation.

### Council Orchestration

```python
session = council.deliberate(
    query="What are the implications?",
    execution_order=[AgentRole.GENERATOR, AgentRole.JUDGE],  # optional
)
```

Returns a `CouncilSession` with `outputs`, `execution_order`, and `get_summary()`.

## Testing

```bash
pip install -e ".[dev,all]"
pytest
```

All tests run offline against `MockLLMClient` — no API keys, no network.

## Extending the Framework

**Add an agent**: subclass `Agent` in `agents/implementations/`, define its output type in `agents/types.py`, implement `deliberate()`, then `council.register_agent(MyAgent(llm))`.

**Add a provider**: if it speaks the OpenAI protocol, add an entry to `FREE_PROVIDERS` in `llm/factory.py` — no new client class needed. Otherwise subclass `LLMClient` from `llm/base_client.py`.

## Configuration

Config loads from YAML/JSON with environment-variable overrides:

```python
from llms_council.config import load_config, get_config

config = load_config("config.yaml")
prompts = get_config().prompts
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — system design
- [Flows](docs/FLOWS.md) — deliberation sequences
- [Integration Guide](docs/INTEGRATION_GUIDE.md) — wiring into an application
- [Verification Layer](docs/VERIFICATION_LAYER.md) — claim verification internals
- [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md)

## Performance Considerations

- **Sequential execution**: agents run one after another; total latency is the sum
- **Context growth**: each agent receives prior outputs, so prompts grow along the chain
- **Parallel execution** for independent agents is planned, not implemented

## License

MIT — see [LICENSE](LICENSE).

## Contributing

Contributions welcome. Please ensure:
- Type hints on all functions
- Unit tests for new agents or providers
- Clear docstrings
- No hardcoded prompts in agent logic
- `pytest` and `ruff check .` pass
