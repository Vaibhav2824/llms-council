# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-08-19

Initial public release.

### Added

- Five-agent council: Generator, Fact Auditor, Adversary, Uncertainty Estimator, Judge.
- `Council` orchestrator with sequential deliberation, context propagation, and
  JSON-serializable `CouncilSession` summaries.
- Verification layer: claim decomposition, evidence retrieval, claim verification,
  and an advanced adversarial agent.
- Production modules: configuration, structured logging, metrics, rate limiting,
  caching, and resilience.
- LLM clients for OpenAI, Anthropic, Ollama, and llama.cpp.
- **Free-provider support** — `LLMFactory.create_free()` selects the first zero-cost
  backend available: local Ollama, Groq, Gemini, or OpenRouter. Raises an error
  listing every option with signup links when none is configured.
- `LLMClient.parse_json()` implemented on the base class, giving every provider
  structured agent output. Tolerates bare JSON, fenced code blocks, and JSON
  embedded in prose via `extract_json()`.
- `coerce_confidence()` maps off-schema model answers (e.g. `"medium"`) onto
  `ConfidenceLevel` instead of raising.
- Packaging: `pyproject.toml` with **zero required dependencies** and per-provider
  extras (`local`, `openai`, `anthropic`, `yaml`, `free`, `all`, `dev`).
- MIT license, `.gitignore`, and GitHub Actions CI across Python 3.10–3.13,
  including a bare-install job that guards against optional-dependency regressions.
- `examples/free_council.py` — zero-cost quickstart.
- Smoke tests covering agent role mapping, offline deliberation, and serialization.

### Fixed

- `llms_council.llm` could not be imported unless `requests` was installed. A
  top-level `import requests` in `local_client.py` made the entire subpackage —
  including `MockLLMClient` — unimportable, which broke test collection outright.
  `requests` is now an optional import guarded at client construction.
- Agents called `llm_client.parse_json()`, which existed only on a legacy client
  interface that was never exported. The documented quickstart crashed with
  `AttributeError` against every shipped client, mock and real alike.
- `GeneratorOutput.content` held an entire `LLMResponse` object instead of the
  response text, producing non-serializable session summaries.
- Removed a duplicate `llms_council/config.py` that was shadowed by the
  `llms_council/config/` package and could never be imported.
- Removed the unused legacy `llms_council/llm/client.py`, consolidating on the
  single `base_client` interface.
- Ollama ignored `temperature` and `max_tokens`. Its native API expects sampling
  settings inside an `options` object; sent at the top level they were silently
  dropped, so generation stopped at the server default and long structured
  replies were cut off mid-JSON. Verified against a live local `llama3.2`: the
  Adversary agent returned 0 counterarguments and 0 vulnerabilities before the
  fix and full results after it.
- `extract_json()` now repairs responses truncated by a token limit, closing
  open containers and discarding a trailing partial value instead of losing the
  entire response. Small local models hit this constantly.

### Changed

- `OpenAIClient` accepts `provider` and `api_key_env`, so every OpenAI-compatible
  vendor is served by one client class rather than a subclass per vendor.
- Repository restructured: tests under `tests/`, runnable samples under
  `examples/`, design documents under `docs/`.
- Replaced 15 generated status-report markdown files with this changelog, an
  honest roadmap, and a rewritten README.

[0.1.0]: https://github.com/Vaibhav2824/llms-council/releases/tag/v0.1.0
