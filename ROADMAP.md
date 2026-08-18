# LLMs Council — Roadmap

## Phase 1: Foundation — complete

- [x] Base `Agent` interface
- [x] Council orchestrator with sequential deliberation
- [x] 5 core agents with structured outputs
- [x] Abstract LLM client (mockable)
- [x] Type-safe dataclasses
- [x] Unit tests
- [x] Documentation

## Phase 2: Production readiness — complete

- [x] Configuration management (YAML/JSON, env overrides)
- [x] Logging and tracing
- [x] Performance metrics
- [x] Error handling and retries
- [x] Rate limiting
- [x] Caching layer

## Phase 3: LLM integrations — complete

- [x] OpenAI integration
- [x] Anthropic integration
- [x] Local LLM support (Ollama, llama.cpp)
- [x] Streaming support
- [x] `parse_json()` on the base client, so every provider drives the agents
- [x] Free providers: Ollama, Groq, Gemini, OpenRouter via `LLMFactory.create_free()`

## Phase 4: Packaging — complete

- [x] `pyproject.toml` with zero required dependencies, optional extras per provider
- [x] MIT license
- [x] GitHub Actions CI across Python 3.10–3.13
- [x] Installable directly from GitHub

## Phase 5: Advanced features — not started

- [ ] Parallel agent execution
- [ ] Async council (`deliberate_async`)
- [ ] Agent feedback loops
- [ ] Dynamic agent composition
- [ ] Multi-turn conversations
- [ ] Batch processing

## Phase 6: Monitoring & analytics — not started

- [ ] Session persistence (database)
- [ ] Metrics dashboard
- [ ] Agent performance analytics
- [ ] Confidence trend analysis

## Phase 7: Extended agents (research) — not started

- [ ] Consensus builder (for disagreements)
- [ ] Meta-judge (judge the judge)
- [ ] Domain-specific validators
- [ ] Ethical auditor

## Considered, not planned

- **PyPI publishing** — installs are served from GitHub for now.
