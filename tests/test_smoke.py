"""End-to-end smoke tests.

Guards the path a new user actually takes: install the package, import it, run a
council. Ported from the old `verify_implementation.py` script so the checks run
in CI instead of by hand.
"""

import json

import pytest

from llms_council.agents.implementations import (
    AdversaryAgent,
    FactAuditorAgent,
    GeneratorAgent,
    JudgeAgent,
    UncertaintyEstimatorAgent,
)
from llms_council.agents.types import AgentRole
from llms_council.llm import MockLLMClient
from llms_council.orchestrator import Council

ALL_AGENTS = [
    (GeneratorAgent, AgentRole.GENERATOR),
    (FactAuditorAgent, AgentRole.FACT_AUDITOR),
    (AdversaryAgent, AgentRole.ADVERSARY),
    (UncertaintyEstimatorAgent, AgentRole.UNCERTAINTY_ESTIMATOR),
    (JudgeAgent, AgentRole.JUDGE),
]


@pytest.mark.parametrize("agent_class,expected_role", ALL_AGENTS)
def test_agent_declares_expected_role(agent_class, expected_role):
    agent = agent_class(MockLLMClient())

    assert agent.role == expected_role


def test_core_package_imports_without_optional_dependencies():
    """`llms_council.llm` must import even when no provider SDK is installed.

    A top-level `import requests` in local_client.py previously made the whole
    subpackage - including MockLLMClient - unimportable in a bare install.
    """
    import importlib

    module = importlib.import_module("llms_council.llm")

    assert module.MockLLMClient is not None
    assert module.LLMFactory is not None


def test_full_council_deliberation_runs_offline():
    """The README quickstart must work with no API key and no network."""
    llm = MockLLMClient()
    council = Council()
    council.register_agents([cls(llm) for cls, _ in ALL_AGENTS])

    session = council.deliberate("What are the risks of autonomous AI systems?")

    assert len(session.outputs) == len(ALL_AGENTS)
    assert session.execution_order[0] == AgentRole.GENERATOR
    assert session.execution_order[-1] == AgentRole.JUDGE


def test_session_summary_is_json_serializable():
    """Sessions are meant to be persisted, so the summary must survive json.dumps."""
    llm = MockLLMClient()
    council = Council()
    council.register_agents([GeneratorAgent(llm), JudgeAgent(llm)])

    summary = council.deliberate("Test query").get_summary()
    encoded = json.dumps(summary)

    assert summary["query"] == "Test query"
    assert json.loads(encoded) == summary


def test_generator_output_content_is_text_not_response_object():
    """Guards the LLMResponse-vs-str mismatch that broke session serialization."""
    output = GeneratorAgent(MockLLMClient()).deliberate({"query": "Test"})

    assert isinstance(output.content, str)


def test_judge_produces_a_usable_verdict():
    llm = MockLLMClient(json_response={"risk_level": "high", "trust_score": 0.2})

    output = JudgeAgent(llm).deliberate({"query": "Test"})

    assert output.risk_level == "high"
    assert output.trust_score == 0.2
