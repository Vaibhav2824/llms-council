"""Agent output schemas and type definitions."""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class AgentRole(str, Enum):
    """Epistemic roles for council agents."""
    GENERATOR = "generator"
    FACT_AUDITOR = "fact_auditor"
    ADVERSARY = "adversary"
    UNCERTAINTY_ESTIMATOR = "uncertainty_estimator"
    JUDGE = "judge"


class ConfidenceLevel(str, Enum):
    """Confidence levels for assessments."""
    VERY_LOW = "very_low"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass
class AgentOutput:
    """Base structured output from any agent."""
    agent_role: AgentRole
    timestamp: datetime
    reasoning: str  # Transparent deliberation process
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "agent_role": self.agent_role.value,
            "timestamp": self.timestamp.isoformat(),
            "reasoning": self.reasoning,
            "metadata": self.metadata,
        }


@dataclass
class GeneratorOutput(AgentOutput):
    """Output from the Generator agent."""
    content: str = ""
    generation_parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update({
            "content": self.content,
            "generation_parameters": self.generation_parameters,
        })
        return base


@dataclass
class FactAuditOutput(AgentOutput):
    """Output from the Fact Auditor agent."""
    claims_identified: list[str] = field(default_factory=list)
    verification_results: dict[str, bool] = field(default_factory=dict)  # claim -> verified status
    confidence: ConfidenceLevel = ConfidenceLevel.MODERATE
    uncertainties: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update({
            "claims_identified": self.claims_identified,
            "verification_results": self.verification_results,
            "confidence": self.confidence.value,
            "uncertainties": self.uncertainties,
        })
        return base


@dataclass
class AdversaryOutput(AgentOutput):
    """Output from the Adversary agent."""
    counterarguments: list[str] = field(default_factory=list)
    vulnerabilities_found: list[str] = field(default_factory=list)
    attack_vectors: list[str] = field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.MODERATE

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update({
            "counterarguments": self.counterarguments,
            "vulnerabilities_found": self.vulnerabilities_found,
            "attack_vectors": self.attack_vectors,
            "confidence": self.confidence.value,
        })
        return base


@dataclass
class UncertaintyEstimate(AgentOutput):
    """Output from the Uncertainty Estimator agent."""
    uncertainty_score: float = 0.5  # 0.0 to 1.0
    confidence_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)  # metric -> (lower, upper)
    sources_of_uncertainty: list[str] = field(default_factory=list)
    aleatory_uncertainty: float = 0.5  # Data uncertainty
    epistemic_uncertainty: float = 0.5  # Model/knowledge uncertainty

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update({
            "uncertainty_score": self.uncertainty_score,
            "confidence_intervals": self.confidence_intervals,
            "sources_of_uncertainty": self.sources_of_uncertainty,
            "aleatory_uncertainty": self.aleatory_uncertainty,
            "epistemic_uncertainty": self.epistemic_uncertainty,
        })
        return base


@dataclass
class JudgeOutput(AgentOutput):
    """Output from the Judge agent."""
    assessment_summary: str = ""
    risk_level: str = "moderate"  # low, moderate, high, critical
    recommendations: list[str] = field(default_factory=list)
    trust_score: float = 0.5  # 0.0 to 1.0
    concerns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update({
            "assessment_summary": self.assessment_summary,
            "risk_level": self.risk_level,
            "recommendations": self.recommendations,
            "trust_score": self.trust_score,
            "concerns": self.concerns,
        })
        return base


def coerce_confidence(value: object) -> "ConfidenceLevel":
    """Map a free-form model answer onto a ConfidenceLevel.

    Smaller local models often ignore the requested vocabulary and return things
    like "medium" or "Very High". Falling back to MODERATE keeps one sloppy field
    from aborting an otherwise valid deliberation.

    Args:
        value: Raw value from the parsed LLM response

    Returns:
        A valid ConfidenceLevel, defaulting to MODERATE.
    """
    if isinstance(value, ConfidenceLevel):
        return value

    normalized = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "medium": ConfidenceLevel.MODERATE,
        "med": ConfidenceLevel.MODERATE,
        "average": ConfidenceLevel.MODERATE,
        "uncertain": ConfidenceLevel.LOW,
        "certain": ConfidenceLevel.VERY_HIGH,
    }
    try:
        return ConfidenceLevel(normalized)
    except ValueError:
        return aliases.get(normalized, ConfidenceLevel.MODERATE)
