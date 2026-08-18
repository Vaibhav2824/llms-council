"""Uncertainty Estimator agent - quantifies confidence and uncertainty."""
from datetime import datetime
from typing import Any

from ..base import Agent
from ..types import AgentRole, UncertaintyEstimate


class UncertaintyEstimatorAgent(Agent):
    """
    Uncertainty Estimator: Quantifies confidence levels and uncertainty sources.

    Role: Epistemic responsibility for reliability assessment.
    """

    def __init__(self, llm_client, name: str = "Uncertainty Estimator"):
        super().__init__(role=AgentRole.UNCERTAINTY_ESTIMATOR, llm_client=llm_client, name=name)

    def deliberate(self, context: dict[str, Any]) -> UncertaintyEstimate:
        """
        Estimate uncertainty across all prior outputs.

        Args:
            context: Contains prior outputs

        Returns:
            UncertaintyEstimate with confidence scores
        """
        prior_context = self._prepare_context_summary(context)

        response = self.llm_client.parse_json(
            prompt=f"""Assess uncertainty in these prior outputs:
{prior_context}

Distinguish between aleatory (data) and epistemic (model/knowledge) uncertainty.
Return JSON with:
- uncertainty_score: 0.0-1.0 overall uncertainty
- confidence_intervals: dict of metric -> [lower, upper]
- sources_of_uncertainty: list of uncertainty sources
- aleatory_uncertainty: 0.0-1.0
- epistemic_uncertainty: 0.0-1.0""",
            system_prompt="You are an expert in uncertainty quantification. Assess reliability and confidence rigorously.",
        )

        reasoning = f"Performed comprehensive uncertainty analysis. Overall uncertainty: {response.get('uncertainty_score', 0.5)}. Separated aleatory and epistemic components."

        return UncertaintyEstimate(
            agent_role=self.role,
            timestamp=datetime.now(),
            reasoning=reasoning,
            uncertainty_score=response.get("uncertainty_score", 0.5),
            confidence_intervals=response.get("confidence_intervals", {}),
            sources_of_uncertainty=response.get("sources_of_uncertainty", []),
            aleatory_uncertainty=response.get("aleatory_uncertainty", 0.5),
            epistemic_uncertainty=response.get("epistemic_uncertainty", 0.5),
        )
