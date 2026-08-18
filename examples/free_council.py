"""Run a full council deliberation at zero cost.

Tries a local Ollama first, then any free cloud tier whose API key is set. Falls
back to the offline mock so this file always runs, even with nothing configured.

Usage:
    python examples/free_council.py
    python examples/free_council.py "Should we deploy this model to production?"
"""

import json
import sys

from llms_council.agents.implementations import (
    AdversaryAgent,
    FactAuditorAgent,
    GeneratorAgent,
    JudgeAgent,
    UncertaintyEstimatorAgent,
)
from llms_council.llm import LLMFactory, MockLLMClient
from llms_council.orchestrator import Council

DEFAULT_QUERY = "What are the risks of deploying autonomous AI agents?"


def build_client():
    """Return the best available zero-cost client.

    Returns:
        A free LLM client, or a MockLLMClient if no free backend is reachable.
    """
    try:
        client = LLMFactory.create_free()
    except Exception as exc:  # noqa: BLE001 - any failure means fall back to mock
        print("No free provider reachable, using the offline mock instead.\n")
        print(f"{exc}\n")
        return MockLLMClient()

    print(f"Using free provider: {client.get_provider().value} ({client.get_model()})\n")
    return client


def main() -> int:
    """Run the council and print its session summary.

    Returns:
        Process exit code.
    """
    query = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUERY
    llm = build_client()

    council = Council()
    council.register_agents([
        GeneratorAgent(llm),
        FactAuditorAgent(llm),
        AdversaryAgent(llm),
        UncertaintyEstimatorAgent(llm),
        JudgeAgent(llm),
    ])

    print(f"Query: {query}\n")
    session = council.deliberate(query)

    for role in session.execution_order:
        print(f"[{role.value}] {session.outputs[role].reasoning}")

    judge = session.outputs.get(next(r for r in session.execution_order if r.value == "judge"))
    print(f"\nRisk level:  {judge.risk_level}")
    print(f"Trust score: {judge.trust_score}")

    print("\nFull session JSON:")
    print(json.dumps(session.get_summary(), indent=2)[:800] + " ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
