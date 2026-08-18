"""Unit tests for council framework."""

from datetime import datetime

import pytest

from llms_council.agents.implementations import (
    FactAuditorAgent,
    GeneratorAgent,
    JudgeAgent,
)
from llms_council.agents.types import AgentRole, GeneratorOutput
from llms_council.llm import MockLLMClient
from llms_council.orchestrator import Council


class TestAgent:
    """Test agent behavior."""

    def test_generator_agent_output_structure(self):
        """Verify generator produces correct output structure."""
        llm = MockLLMClient()
        agent = GeneratorAgent(llm)

        output = agent.deliberate({"query": "Test query"})

        assert output.agent_role == AgentRole.GENERATOR
        assert isinstance(output, GeneratorOutput)
        assert output.content is not None
        assert output.reasoning is not None
        assert isinstance(output.timestamp, datetime)

    def test_agent_context_propagation(self):
        """Verify agents receive and process context."""
        llm = MockLLMClient()
        agent = GeneratorAgent(llm)

        context = {"query": "What is AI?", "custom_key": "custom_value"}
        output = agent.deliberate(context)

        # Agent should handle context gracefully
        assert output is not None
        assert output.agent_role == AgentRole.GENERATOR


class TestCouncil:
    """Test council orchestration."""

    def test_council_agent_registration(self):
        """Test agent registration."""
        council = Council()
        llm = MockLLMClient()

        agent = GeneratorAgent(llm)
        council.register_agent(agent)

        assert agent.role in council.agents
        assert council.agents[agent.role] == agent

    def test_council_duplicate_registration_raises(self):
        """Verify duplicate agent registration fails."""
        council = Council()
        llm = MockLLMClient()

        agent = GeneratorAgent(llm)
        council.register_agent(agent)

        with pytest.raises(ValueError, match="already registered"):
            council.register_agent(agent)

    def test_council_deliberation_without_agents_raises(self):
        """Verify council requires agents to deliberate."""
        council = Council()

        with pytest.raises(ValueError, match="No agents registered"):
            council.deliberate("Test query")

    def test_council_deliberation_sequence(self):
        """Test complete deliberation sequence."""
        council = Council()
        llm = MockLLMClient()

        agents = [
            GeneratorAgent(llm),
            FactAuditorAgent(llm),
            JudgeAgent(llm),
        ]
        council.register_agents(agents)

        session = council.deliberate("What is the impact of AI?")

        assert session is not None
        assert len(session.outputs) == 3
        assert all(role in session.outputs for role in [
            AgentRole.GENERATOR,
            AgentRole.FACT_AUDITOR,
            AgentRole.JUDGE,
        ])

    def test_council_execution_order(self):
        """Verify execution order matches specified sequence."""
        council = Council()
        llm = MockLLMClient()

        agents = [
            JudgeAgent(llm),
            GeneratorAgent(llm),
            FactAuditorAgent(llm),
        ]
        council.register_agents(agents)

        custom_order = [
            AgentRole.GENERATOR,
            AgentRole.FACT_AUDITOR,
            AgentRole.JUDGE,
        ]
        session = council.deliberate("Test", execution_order=custom_order)

        assert session.execution_order == custom_order

    def test_council_session_serialization(self):
        """Test session can be serialized to dict."""
        council = Council()
        llm = MockLLMClient()

        council.register_agents([
            GeneratorAgent(llm),
            JudgeAgent(llm),
        ])

        session = council.deliberate("Test query")
        summary = session.get_summary()

        assert "session_id" in summary
        assert "query" in summary
        assert "execution_order" in summary
        assert "outputs" in summary
        assert summary["query"] == "Test query"


class TestAgentOutput:
    """Test output serialization."""

    def test_generator_output_to_dict(self):
        """Verify GeneratorOutput serializes correctly."""
        output = GeneratorOutput(
            agent_role=AgentRole.GENERATOR,
            timestamp=datetime.now(),
            reasoning="Test reasoning",
            content="Test content",
            generation_parameters={"temp": 0.7},
        )

        data = output.to_dict()

        assert data["agent_role"] == "generator"
        assert data["content"] == "Test content"
        assert data["generation_parameters"]["temp"] == 0.7
        assert "timestamp" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
