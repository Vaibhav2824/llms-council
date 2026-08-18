"""Claim verification - matching claims against evidence."""
from abc import ABC, abstractmethod
from collections.abc import Callable

from .evidence_retrieval import EvidenceRetriever
from .types import (
    Claim,
    Document,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
)


class ClaimVerifier(ABC):
    """Abstract interface for claim verification."""

    @abstractmethod
    def verify_claim(self, claim: Claim, documents: list[Document]) -> VerificationResult:
        """
        Verify a claim against evidence documents.

        Args:
            claim: The claim to verify
            documents: Evidence documents to check against

        Returns:
            VerificationResult with status and evidence references
        """
        pass


class LLMClaimVerifier(ClaimVerifier):
    """Uses LLM to verify claims against evidence."""

    def __init__(self, llm_client: Callable):
        """
        Initialize claim verifier.

        Args:
            llm_client: Callable LLM interface
        """
        self.llm_client = llm_client

    def verify_claim(self, claim: Claim, documents: list[Document]) -> VerificationResult:
        """
        Verify claim using LLM analysis of evidence.

        The LLM is instructed to:
        - Determine if evidence supports, contradicts, or doesn't address the claim
        - Identify which documents are relevant
        - Provide confidence score
        """
        # Format documents for LLM
        docs_text = "\n\n".join([
            f"[{doc.document_id}] {doc.source} ({doc.credibility_score:.2f} credibility):\n{doc.content}"
            for doc in documents
        ])

        response = self.llm_client.parse_json(
            prompt=f"""Verify this claim against the evidence:

CLAIM: {claim.text}

EVIDENCE DOCUMENTS:
{docs_text}

Determine: Is the claim SUPPORTED, CONTRADICTED, or UNVERIFIABLE by the evidence?

Return JSON with:
- status: supported|contradicted|unverifiable|partially_supported
- confidence: 0.0-1.0 confidence in this assessment
- supporting_docs: list of document IDs that support it
- contradicting_docs: list of document IDs that contradict it
- reasoning: brief explanation""",
            system_prompt="Carefully analyze whether the claim is supported by evidence. Be precise.",
        )

        supporting = response.get("supporting_docs", [])
        contradicting = response.get("contradicting_docs", [])

        return VerificationResult(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            status=VerificationStatus(response.get("status", "unverifiable")),
            confidence=float(response.get("confidence", 0.5)),
            supporting_documents=supporting,
            contradicting_documents=contradicting,
            reasoning=response.get("reasoning", ""),
        )


class MockClaimVerifier(ClaimVerifier):
    """Mock claim verifier for testing."""

    def verify_claim(self, claim: Claim, documents: list[Document]) -> VerificationResult:
        """
        Mock verification logic.

        Simple heuristic: if any document contains key terms from the claim,
        mark as supported; if documents have contradictory language, mark as contradicted.
        """
        claim_lower = claim.text.lower()
        claim_terms = set(claim_lower.split())

        supporting_docs = []
        contradicting_docs = []
        confidence = 0.6

        for doc in documents:
            doc_lower = doc.content.lower()

            # Check for term overlap
            overlap = sum(1 for term in claim_terms if term in doc_lower and len(term) > 3)

            if overlap > 0:
                # Simple heuristic: if no negation, support; if negation, contradict
                if "not" not in doc_lower or "no " not in doc_lower:
                    supporting_docs.append(doc.document_id)
                    confidence = max(confidence, doc.credibility_score * 0.8)
                else:
                    contradicting_docs.append(doc.document_id)
                    confidence = max(confidence, doc.credibility_score * 0.6)

        # Determine status
        if contradicting_docs and not supporting_docs:
            status = VerificationStatus.CONTRADICTED
        elif supporting_docs:
            status = VerificationStatus.SUPPORTED if not contradicting_docs else VerificationStatus.PARTIALLY_SUPPORTED
        else:
            status = VerificationStatus.UNVERIFIABLE

        return VerificationResult(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            status=status,
            confidence=confidence,
            supporting_documents=supporting_docs,
            contradicting_documents=contradicting_docs,
            reasoning=f"Mock verification: {len(supporting_docs)} supporting, {len(contradicting_docs)} contradicting.",
        )


class VerificationPipeline:
    """Pipeline for verifying all claims in an answer."""

    def __init__(
        self,
        claim_verifier: ClaimVerifier,
        evidence_retriever: EvidenceRetriever,
    ):
        """
        Initialize verification pipeline.

        Args:
            claim_verifier: Verifier to check claims
            evidence_retriever: Retriever to get evidence
        """
        self.claim_verifier = claim_verifier
        self.evidence_retriever = evidence_retriever

    def verify_claims(
        self,
        query: str,
        claims: list[Claim],
        answer: str,
    ) -> VerificationReport:
        """
        Verify all claims in an answer.

        Args:
            query: Original query
            claims: Claims to verify
            answer: Generated answer text

        Returns:
            Complete verification report
        """
        results = []

        for claim in claims:
            # Retrieve evidence for this claim
            documents = self.evidence_retriever.retrieve_for_claim(claim, limit=5)

            # Verify claim against evidence
            result = self.claim_verifier.verify_claim(claim, documents)
            results.append(result)

        # Build report
        report = VerificationReport(
            query=query,
            generated_answer=answer,
            total_claims=len(claims),
            verification_results=results,
        )

        return report
