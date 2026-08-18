"""Council orchestrator and execution logic."""
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from ..agents.base import Agent
from ..agents.types import AgentOutput, AgentRole


@dataclass
class CouncilSession:
    """Records a single council deliberation session."""
    session_id: str
    query: str
    created_at: datetime
    outputs: dict[AgentRole, AgentOutput] = field(default_factory=dict)
    execution_order: list[AgentRole] = field(default_factory=list)

    def add_output(self, output: AgentOutput) -> None:
        """Add agent output to session."""
        self.outputs[output.agent_role] = output
        if output.agent_role not in self.execution_order:
            self.execution_order.append(output.agent_role)

    def get_summary(self) -> dict:
        """Return serialized summary of session."""
        return {
            "session_id": self.session_id,
            "query": self.query,
            "created_at": self.created_at.isoformat(),
            "execution_order": [r.value for r in self.execution_order],
            "outputs": {role.value: output.to_dict() for role, output in self.outputs.items()},
        }


class Council:
    """
    Orchestrates sequential agent deliberation.

    Agents are invoked in order, with each agent seeing prior outputs.
    This enables building context-aware reasoning chains.
    """

    def __init__(self, session_id_generator: Callable[[], str] | None = None):
        """
        Initialize council.

        Args:
            session_id_generator: Optional custom ID generator
        """
        self.agents: dict[AgentRole, Agent] = {}
        self.session_id_generator = session_id_generator or self._default_id_generator
        self._session_counter = 0

    def register_agent(self, agent: Agent) -> None:
        """Register an agent with the council."""
        if agent.role in self.agents:
            raise ValueError(f"Agent with role {agent.role} already registered")
        self.agents[agent.role] = agent

    def register_agents(self, agents: list[Agent]) -> None:
        """Register multiple agents."""
        for agent in agents:
            self.register_agent(agent)

    def deliberate(
        self,
        query: str,
        execution_order: list[AgentRole] | None = None,
    ) -> CouncilSession:
        """
        Execute council deliberation sequentially.

        Args:
            query: The question or prompt for the council
            execution_order: Order in which to invoke agents (default: all agents in order)

        Returns:
            CouncilSession with all agent outputs
        """
        if not self.agents:
            raise ValueError("No agents registered with council")

        session_id = self.session_id_generator()
        session = CouncilSession(
            session_id=session_id,
            query=query,
            created_at=datetime.now(),
        )

        # Determine execution order
        if execution_order is None:
            # Default order: Generator → Fact Auditor → Adversary → Uncertainty → Judge
            default_order = [
                AgentRole.GENERATOR,
                AgentRole.FACT_AUDITOR,
                AgentRole.ADVERSARY,
                AgentRole.UNCERTAINTY_ESTIMATOR,
                AgentRole.JUDGE,
            ]
            execution_order = [r for r in default_order if r in self.agents]

        # Execute agents sequentially
        context = {"query": query}
        for role in execution_order:
            if role not in self.agents:
                continue

            agent = self.agents[role]
            output = agent.deliberate(context)
            session.add_output(output)
            context[role] = output

        return session

    def _default_id_generator(self) -> str:
        """Generate unique session ID."""
        self._session_counter += 1
        return f"session_{self._session_counter}_{datetime.now().timestamp()}"
