"""Base agent interface and abstract class."""
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from .types import AgentOutput, AgentRole


class Agent(ABC):
    """Abstract base class for all council agents."""

    def __init__(
        self,
        role: AgentRole,
        llm_client: Callable,
        name: str | None = None,
    ):
        """
        Initialize an agent.

        Args:
            role: The epistemic role of this agent
            llm_client: Callable LLM interface (mockable)
            name: Optional human-readable name
        """
        self.role = role
        self.llm_client = llm_client
        self.name = name or role.value

    @abstractmethod
    def deliberate(self, context: dict[str, Any]) -> AgentOutput:
        """
        Perform agent's deliberation on given context.

        Args:
            context: Shared context dictionary with prior outputs

        Returns:
            Structured AgentOutput with reasoning and findings
        """
        pass

    def _prepare_context_summary(self, context: dict[str, Any]) -> str:
        """Helper to summarize prior agent outputs for context."""
        if not context:
            return "No prior context."

        summary_parts = []
        for value in context.values():
            if isinstance(value, AgentOutput):
                summary_parts.append(
                    f"- {value.agent_role.value}: {value.reasoning[:100]}..."
                )
        return "\n".join(summary_parts) if summary_parts else "No prior outputs."
