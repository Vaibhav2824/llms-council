"""Fact Auditor agent - verifies claims."""
from datetime import datetime
from typing import Any

from ..base import Agent
from ..types import AgentRole, FactAuditOutput, coerce_confidence


class FactAuditorAgent(Agent):
    """
    Fact Auditor: Verifies factual accuracy of claims.

    Role: Epistemic responsibility for verification and consistency.
    """

    def __init__(self, llm_client, name: str = "Fact Auditor"):
        super().__init__(role=AgentRole.FACT_AUDITOR, llm_client=llm_client, name=name)

    def deliberate(self, context: dict[str, Any]) -> FactAuditOutput:
        """
        Audit facts in prior agent outputs.

        Args:
            context: Contains prior outputs

        Returns:
            FactAuditOutput with verification results
        """
        prior_context = self._prepare_context_summary(context)

        response = self.llm_client.parse_json(
            prompt=f"""Review these prior outputs for factual accuracy:
{prior_context}

Identify key claims and verify them. Return JSON with:
- claims_identified: list of claims
- verification_results: dict of claim -> boolean
- confidence: low/moderate/high
- uncertainties: list of uncertain claims""",
            system_prompt="You are a rigorous fact-checker. Verify claims against reliable knowledge.",
        )

        reasoning = f"Audited {len(response.get('claims_identified', []))} claims from prior outputs. Applied verification criteria to assess factual accuracy."

        return FactAuditOutput(
            agent_role=self.role,
            timestamp=datetime.now(),
            reasoning=reasoning,
            claims_identified=response.get("claims_identified", []),
            verification_results=response.get("verification_results", {}),
            confidence=coerce_confidence(response.get("confidence", "moderate")),
            uncertainties=response.get("uncertainties", []),
        )
