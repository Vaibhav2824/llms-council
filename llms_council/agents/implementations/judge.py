"""Judge agent - synthesizes and assesses risk."""
from datetime import datetime
from typing import Any

from ..base import Agent
from ..types import AgentRole, JudgeOutput


class JudgeAgent(Agent):
    """
    Judge: Synthesizes all prior outputs and assesses trust/risk.

    Role: Epistemic responsibility for synthesis and judgment.
    """

    def __init__(self, llm_client, name: str = "Judge"):
        super().__init__(role=AgentRole.JUDGE, llm_client=llm_client, name=name)

    def deliberate(self, context: dict[str, Any]) -> JudgeOutput:
        """
        Synthesize all agent outputs and produce final judgment.

        Args:
            context: Contains all prior agent outputs

        Returns:
            JudgeOutput with risk assessment and recommendations
        """
        prior_context = self._prepare_context_summary(context)

        response = self.llm_client.parse_json(
            prompt=f"""Synthesize these comprehensive council deliberations:
{prior_context}

Consider verification results, challenges, uncertainties, and risks.
Return JSON with:
- assessment_summary: synthesis of all inputs
- risk_level: low/moderate/high/critical
- recommendations: list of recommended actions
- trust_score: 0.0-1.0
- concerns: list of major concerns""",
            system_prompt="You are a wise judge synthesizing expert analyses. Produce balanced, well-reasoned assessments.",
        )

        reasoning = f"Synthesized outputs from all agents. Risk level: {response.get('risk_level', 'moderate')}. Trust score: {response.get('trust_score', 0.5)}."

        return JudgeOutput(
            agent_role=self.role,
            timestamp=datetime.now(),
            reasoning=reasoning,
            assessment_summary=response.get("assessment_summary", ""),
            risk_level=response.get("risk_level", "moderate"),
            recommendations=response.get("recommendations", []),
            trust_score=response.get("trust_score", 0.5),
            concerns=response.get("concerns", []),
        )
