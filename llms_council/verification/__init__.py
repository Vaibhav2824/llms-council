"""Verification and challenge layer module."""

from .adversarial_agent import (
    AdvancedAdversaryAgent,
    MockAdvancedAdversaryAgent,
)
from .claim_decomposition import (
    ClaimDecomposer,
    LLMClaimDecomposer,
    MockClaimDecomposer,
)
from .claim_verification import (
    ClaimVerifier,
    LLMClaimVerifier,
    MockClaimVerifier,
    VerificationPipeline,
)
from .evidence_retrieval import (
    EvidenceRetriever,
    MockEvidenceRetriever,
)
from .types import (
    AdversarialAnalysis,
    AdversarialChallenge,
    Claim,
    ClaimDecomposition,
    ClaimType,
    Document,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
)

__all__ = [
    # Types
    "VerificationStatus",
    "ClaimType",
    "Claim",
    "Document",
    "VerificationResult",
    "ClaimDecomposition",
    "VerificationReport",
    "AdversarialChallenge",
    "AdversarialAnalysis",
    # Claim Decomposition
    "ClaimDecomposer",
    "LLMClaimDecomposer",
    "MockClaimDecomposer",
    # Evidence Retrieval
    "EvidenceRetriever",
    "MockEvidenceRetriever",
    # Claim Verification
    "ClaimVerifier",
    "LLMClaimVerifier",
    "MockClaimVerifier",
    "VerificationPipeline",
    # Adversarial
    "AdvancedAdversaryAgent",
    "MockAdvancedAdversaryAgent",
]
