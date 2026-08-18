"""Enhanced adversarial agent for structured challenge analysis."""
from collections.abc import Callable
from typing import Any

from ..agents.base import Agent
from ..agents.types import AgentRole
from .types import AdversarialAnalysis, AdversarialChallenge


class AdvancedAdversaryAgent(Agent):
    """
    Advanced adversarial agent that identifies structured challenges.

    Identifies:
    - Logical assumptions that could be invalid
    - Edge cases and boundary conditions
    - Potential counterexamples
    - Reasoning vulnerabilities
    - Missing context or qualifications
    """

    def __init__(self, llm_client: Callable, name: str = "Advanced Adversary"):
        super().__init__(
            role=AgentRole.ADVERSARY,
            llm_client=llm_client,
            name=name,
        )

    def deliberate(self, context: dict[str, Any]) -> AdversarialAnalysis:
        """
        Analyze for adversarial challenges.

        Args:
            context: Contains 'query', 'generator' (GeneratorOutput),
                    and optionally 'fact_auditor' (FactAuditOutput)

        Returns:
            AdversarialAnalysis with structured challenges
        """
        query = context.get("query", "")
        generator_output = context.get("generator")

        # Extract content to analyze
        answer_text = ""
        if generator_output and hasattr(generator_output, "content"):
            answer_text = generator_output.content
        else:
            answer_text = query

        # Get LLM to identify challenges
        response = self.llm_client.parse_json(
            prompt=f"""Conduct a structured adversarial analysis of this answer.

QUERY: {query}

ANSWER: {answer_text}

Identify specific, structured challenges:

For EACH challenge, identify:
1. Challenge type: assumption|edge_case|logical_flaw|missing_context|oversimplification
2. Description: What is problematic about the answer?
3. Severity: low|medium|high|critical
4. Counterexample: A specific case where this breaks (if applicable)
5. Mitigation: How could the answer be improved?

Return JSON with:
- challenges: list of objects with the fields above
- overall_vulnerability_score: 0.0-1.0 (1.0 = highly vulnerable to challenge)
- reasoning: Brief summary of adversarial findings""",
            system_prompt="You are an adversarial analyst. Identify specific, actionable vulnerabilities. Focus on failure modes, not general critique.",
        )

        # Parse challenges
        challenges = []
        for idx, challenge_data in enumerate(response.get("challenges", [])):
            challenge = AdversarialChallenge(
                challenge_id=f"adv_challenge_{idx}",
                challenge_type=challenge_data.get("challenge_type", "assumption"),
                description=challenge_data.get("description", ""),
                severity=challenge_data.get("severity", "medium"),
                counterexample=challenge_data.get("counterexample"),
                mitigation=challenge_data.get("mitigation"),
            )
            challenges.append(challenge)

        overall_score = float(response.get("overall_vulnerability_score", 0.5))
        reasoning = response.get("reasoning", "")

        return AdversarialAnalysis(
            query=query,
            answer_summary=answer_text[:200] if answer_text else "",
            challenges=challenges,
            reasoning=reasoning,
            overall_vulnerability_score=overall_score,
        )


class MockAdvancedAdversaryAgent(Agent):
    """Mock advanced adversary agent for testing."""

    def __init__(self, name: str = "Mock Advanced Adversary"):
        from ..llm import MockLLMClient
        super().__init__(
            role=AgentRole.ADVERSARY,
            llm_client=MockLLMClient(),
            name=name,
        )

    def deliberate(self, context: dict[str, Any]) -> AdversarialAnalysis:
        """Return mock adversarial analysis."""
        query = context.get("query", "")

        # Create mock challenges
        challenges = [
            AdversarialChallenge(
                challenge_id="adv_challenge_0",
                challenge_type="assumption",
                description="Answer assumes uniform conditions across all contexts",
                severity="medium",
                counterexample="In restrictive regulatory environments, innovation may be encouraged through niche safety-focused startups",
                mitigation="Acknowledge regional variation in regulatory impact",
            ),
            AdversarialChallenge(
                challenge_id="adv_challenge_1",
                challenge_type="missing_context",
                description="Answer doesn't address short-term vs long-term effects",
                severity="high",
                counterexample="Regulation may reduce innovation in year 1 but increase it in year 3 through safety-first practices",
                mitigation="Separate analysis into temporal phases",
            ),
            AdversarialChallenge(
                challenge_id="adv_challenge_2",
                challenge_type="edge_case",
                description="Doesn't account for paradoxical effects in competitive dynamics",
                severity="medium",
                counterexample="Strict regulation might eliminate weak competitors, leaving stronger funded companies with more R&D resources",
                mitigation="Analyze competitive consolidation effects",
            ),
        ]

        return AdversarialAnalysis(
            query=query,
            answer_summary="Mock analysis of regulatory implications",
            challenges=challenges,
            reasoning="Mock adversarial analysis identified structural weaknesses in the original reasoning.",
            overall_vulnerability_score=0.65,
        )
