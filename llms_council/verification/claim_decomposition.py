"""Claim decomposition - extracting atomic claims from text."""
from abc import ABC, abstractmethod
from collections.abc import Callable

from .types import Claim, ClaimDecomposition, ClaimType


class ClaimDecomposer(ABC):
    """Abstract interface for claim extraction."""

    @abstractmethod
    def decompose(self, text: str) -> ClaimDecomposition:
        """
        Extract atomic claims from text.

        Args:
            text: The text to extract claims from

        Returns:
            ClaimDecomposition with extracted claims
        """
        pass


class LLMClaimDecomposer(ClaimDecomposer):
    """Uses LLM to decompose text into atomic claims."""

    def __init__(self, llm_client: Callable):
        """
        Initialize claim decomposer.

        Args:
            llm_client: Callable LLM interface
        """
        self.llm_client = llm_client

    def decompose(self, text: str) -> ClaimDecomposition:
        """
        Extract claims from text using LLM.

        The LLM is instructed to:
        - Break text into atomic, factual claims
        - Identify claim types
        - Extract subjects and predicates
        - Assign confidence scores
        """
        # Call LLM to extract claims
        response = self.llm_client.parse_json(
            prompt=f"""Extract atomic, factual claims from this text:

{text}

Return JSON with:
- claims: list of objects with:
  - text: the claim
  - claim_type: factual|causal|evaluative|definitional|normative
  - subject: main subject of claim
  - predicate: what is asserted
  - confidence: 0.0-1.0 confidence this is a true atomic claim""",
            system_prompt="Extract factual claims. Each claim should be simple, atomic, and verifiable.",
        )

        claims = []
        for idx, claim_data in enumerate(response.get("claims", [])):
            claim = Claim(
                claim_id=f"claim_{idx}",
                text=claim_data.get("text", ""),
                claim_type=ClaimType(claim_data.get("claim_type", "factual")),
                confidence=float(claim_data.get("confidence", 0.8)),
                subject=claim_data.get("subject"),
                predicate=claim_data.get("predicate"),
            )
            claims.append(claim)

        return ClaimDecomposition(
            original_text=text,
            claims=claims,
            extraction_confidence=0.7,
        )


class MockClaimDecomposer(ClaimDecomposer):
    """Mock claim decomposer for testing."""

    def decompose(self, text: str) -> ClaimDecomposition:
        """Return mock decomposition."""
        # Extract simple sentences as mock claims
        sentences = text.split(".")
        claims = []

        for idx, sentence in enumerate(sentences[:3]):  # Mock: first 3 sentences
            sentence = sentence.strip()
            if len(sentence) > 10:  # Only non-trivial sentences
                claim = Claim(
                    claim_id=f"claim_{idx}",
                    text=sentence,
                    claim_type=ClaimType.FACTUAL,
                    confidence=0.75,
                    subject=sentence.split()[0] if sentence.split() else "unknown",
                    predicate=sentence.split()[1] if len(sentence.split()) > 1 else "unknown",
                )
                claims.append(claim)

        return ClaimDecomposition(
            original_text=text,
            claims=claims,
            extraction_confidence=0.7,
        )
