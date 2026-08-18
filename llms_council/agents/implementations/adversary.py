"""Adversary agent - challenges and finds vulnerabilities."""
from datetime import datetime
from typing import Any

from ..base import Agent
from ..types import AdversaryOutput, AgentRole, coerce_confidence


class AdversaryAgent(Agent):
    """
    Adversary: Challenges claims and finds vulnerabilities.

    Role: Epistemic responsibility for critical examination.
    """

    def __init__(self, llm_client, name: str = "Adversary"):
        super().__init__(role=AgentRole.ADVERSARY, llm_client=llm_client, name=name)

    def deliberate(self, context: dict[str, Any]) -> AdversaryOutput:
        """
        Generate counterarguments and identify vulnerabilities.

        Args:
            context: Contains prior outputs

        Returns:
            AdversaryOutput with challenges and vulnerabilities
        """
        prior_context = self._prepare_context_summary(context)

        response = self.llm_client.parse_json(
            prompt=f"""Challenge and critique these prior outputs:
{prior_context}

Act as a critical adversary. Return JSON with:
- counterarguments: list of opposing arguments
- vulnerabilities_found: list of logical/factual gaps
- attack_vectors: list of ways to challenge the conclusion
- confidence: low/moderate/high""",
            system_prompt="You are a critical adversary. Find weaknesses, logical gaps, and alternative interpretations.",
        )

        reasoning = f"Identified {len(response.get('vulnerabilities_found', []))} vulnerabilities and {len(response.get('counterarguments', []))} counterarguments through adversarial analysis."

        return AdversaryOutput(
            agent_role=self.role,
            timestamp=datetime.now(),
            reasoning=reasoning,
            counterarguments=response.get("counterarguments", []),
            vulnerabilities_found=response.get("vulnerabilities_found", []),
            attack_vectors=response.get("attack_vectors", []),
            confidence=coerce_confidence(response.get("confidence", "moderate")),
        )
