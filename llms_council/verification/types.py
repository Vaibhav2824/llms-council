"""Type definitions for the verification and challenge layer."""
from dataclasses import dataclass, field
from enum import Enum


class VerificationStatus(str, Enum):
    """Status of claim verification against evidence."""
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"
    PARTIALLY_SUPPORTED = "partially_supported"


class ClaimType(str, Enum):
    """Classification of claim types."""
    FACTUAL = "factual"
    CAUSAL = "causal"
    EVALUATIVE = "evaluative"
    DEFINITIONAL = "definitional"
    NORMATIVE = "normative"


@dataclass
class Claim:
    """An atomic, factual claim extracted from text."""
    claim_id: str
    text: str
    claim_type: ClaimType = ClaimType.FACTUAL
    confidence: float = 0.8  # Confidence that this is a true atomic claim
    subject: str | None = None  # Main subject of the claim
    predicate: str | None = None  # What is asserted about subject

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "claim_type": self.claim_type.value,
            "confidence": self.confidence,
            "subject": self.subject,
            "predicate": self.predicate,
        }


@dataclass
class Document:
    """A source document for evidence."""
    document_id: str
    content: str
    source: str  # e.g., "Wikipedia", "Academic Paper", "News Article"
    timestamp: str  # ISO format
    credibility_score: float  # 0.0 to 1.0 - higher = more credible
    topic: str | None = None

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "content": self.content,
            "source": self.source,
            "timestamp": self.timestamp,
            "credibility_score": self.credibility_score,
            "topic": self.topic,
        }


@dataclass
class VerificationResult:
    """Result of verifying a claim against evidence."""
    claim_id: str
    claim_text: str
    status: VerificationStatus
    confidence: float  # 0.0 to 1.0
    supporting_documents: list[str] = field(default_factory=list)  # document IDs
    contradicting_documents: list[str] = field(default_factory=list)  # document IDs
    reasoning: str = ""  # Explanation of verification result

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "status": self.status.value,
            "confidence": self.confidence,
            "supporting_documents": self.supporting_documents,
            "contradicting_documents": self.contradicting_documents,
            "reasoning": self.reasoning,
        }


@dataclass
class ClaimDecomposition:
    """Result of extracting claims from text."""
    original_text: str
    claims: list[Claim] = field(default_factory=list)
    extraction_confidence: float = 0.7  # Overall confidence in extraction

    def to_dict(self) -> dict:
        return {
            "original_text": self.original_text,
            "claims": [c.to_dict() for c in self.claims],
            "extraction_confidence": self.extraction_confidence,
        }


@dataclass
class VerificationReport:
    """Complete report of claim verification."""
    query: str
    generated_answer: str
    total_claims: int
    verification_results: list[VerificationResult] = field(default_factory=list)
    summary_statistics: dict = field(default_factory=dict)

    @property
    def supported_count(self) -> int:
        return sum(1 for r in self.verification_results if r.status == VerificationStatus.SUPPORTED)

    @property
    def contradicted_count(self) -> int:
        return sum(1 for r in self.verification_results if r.status == VerificationStatus.CONTRADICTED)

    @property
    def unverifiable_count(self) -> int:
        return sum(1 for r in self.verification_results if r.status == VerificationStatus.UNVERIFIABLE)

    @property
    def support_rate(self) -> float:
        if not self.verification_results:
            return 0.0
        return self.supported_count / len(self.verification_results)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "generated_answer": self.generated_answer,
            "total_claims": self.total_claims,
            "verification_results": [r.to_dict() for r in self.verification_results],
            "supported_count": self.supported_count,
            "contradicted_count": self.contradicted_count,
            "unverifiable_count": self.unverifiable_count,
            "support_rate": self.support_rate,
        }


@dataclass
class AdversarialChallenge:
    """A specific challenge to the generated answer."""
    challenge_id: str
    challenge_type: str  # e.g., "assumption", "edge_case", "logical_flaw"
    description: str
    severity: str  # "low", "medium", "high", "critical"
    affected_claims: list[str] = field(default_factory=list)  # claim IDs
    counterexample: str | None = None
    mitigation: str | None = None

    def to_dict(self) -> dict:
        return {
            "challenge_id": self.challenge_id,
            "challenge_type": self.challenge_type,
            "description": self.description,
            "severity": self.severity,
            "affected_claims": self.affected_claims,
            "counterexample": self.counterexample,
            "mitigation": self.mitigation,
        }


@dataclass
class AdversarialAnalysis:
    """Structured adversarial analysis output."""
    query: str
    answer_summary: str
    challenges: list[AdversarialChallenge] = field(default_factory=list)
    reasoning: str = ""
    overall_vulnerability_score: float = 0.5  # 0.0 = no vulnerabilities, 1.0 = critical

    def critical_challenges(self) -> list[AdversarialChallenge]:
        return [c for c in self.challenges if c.severity == "critical"]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer_summary": self.answer_summary,
            "challenges": [c.to_dict() for c in self.challenges],
            "reasoning": self.reasoning,
            "overall_vulnerability_score": self.overall_vulnerability_score,
            "critical_challenge_count": len(self.critical_challenges()),
        }
