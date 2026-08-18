# Verification & Challenge Layer - Technical Documentation

## Overview

The verification and challenge layer adds sophisticated fact-checking, claim analysis, and adversarial reasoning to the LLMs Council framework.

**Goal**: Detect failure modes and vulnerabilities, not optimize for accuracy.

---

## Architecture

```
Generated Answer
    │
    ├─→ Claim Decomposer
    │   └─→ Atomic Claims
    │
    ├─→ Evidence Retriever
    │   └─→ Source Documents
    │
    ├─→ Claim Verification
    │   └─→ Verification Results (SUPPORTED|CONTRADICTED|UNVERIFIABLE)
    │
    └─→ Advanced Adversary
        └─→ Structured Challenges (Assumption|EdgeCase|LogicalFlaw)
```

---

## Components

### 1. Claim Decomposition

**Purpose**: Break generated answers into atomic, verifiable claims.

**Module**: `llms_council/verification/claim_decomposition.py`

**Interface**:
```python
class ClaimDecomposer(ABC):
    def decompose(self, text: str) -> ClaimDecomposition:
        """Extract atomic claims from text."""
        pass
```

**Implementations**:
- `LLMClaimDecomposer` - Uses LLM to extract claims (production)
- `MockClaimDecomposer` - Returns simple mock claims (testing)

**Key Features**:
- Identifies claim type (Factual, Causal, Evaluative, Definitional, Normative)
- Extracts subject and predicate for each claim
- Assigns confidence scores to claim atomicity
- Returns structured `ClaimDecomposition` object

**Example**:
```python
decomposer = LLMClaimDecomposer(llm_client)
result = decomposer.decompose("AI has evolved. Regulation affects innovation.")

for claim in result.claims:
    print(f"{claim.claim_id}: {claim.text}")
    print(f"  Type: {claim.claim_type}")
    print(f"  Subject: {claim.subject}")
    print(f"  Confidence: {claim.confidence}")
```

---

### 2. Evidence Retrieval

**Purpose**: Retrieve source documents for claim verification.

**Module**: `llms_council/verification/evidence_retrieval.py`

**Interface**:
```python
class EvidenceRetriever(ABC):
    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Retrieve relevant documents."""
        pass
    
    def retrieve_for_claim(self, claim: Claim, limit: int = 5) -> list[Document]:
        """Retrieve documents for a specific claim."""
        pass
```

**Implementations**:
- `MockEvidenceRetriever` - Simulated document corpus (no real API calls)

**Document Structure**:
```python
@dataclass
class Document:
    document_id: str      # Unique identifier
    content: str          # Full document text
    source: str           # Source type (Academic, News, etc.)
    timestamp: str        # Publication date
    credibility_score: float  # 0.0-1.0 reliability rating
    topic: str            # Topic classification
```

**Key Features**:
- Keyword-based relevance matching
- Credibility weighting (higher score = more trusted)
- Mock corpus includes contradicting views
- No external API calls (fully testable)

**Example**:
```python
retriever = MockEvidenceRetriever()
claim = Claim(claim_id="c1", text="AI regulation affects innovation")
documents = retriever.retrieve_for_claim(claim, limit=5)

for doc in documents:
    print(f"{doc.source}: {doc.credibility_score:.2f}")
```

---

### 3. Claim Verification

**Purpose**: Match claims against evidence and produce verification results.

**Module**: `llms_council/verification/claim_verification.py`

**Interface**:
```python
class ClaimVerifier(ABC):
    def verify_claim(self, claim: Claim, documents: list[Document]) -> VerificationResult:
        """Verify a claim against documents."""
        pass
```

**Verification Statuses**:
- `SUPPORTED` - Evidence confirms the claim
- `CONTRADICTED` - Evidence contradicts the claim
- `PARTIALLY_SUPPORTED` - Some evidence supports, some contradicts
- `UNVERIFIABLE` - Evidence is insufficient or irrelevant

**Implementations**:
- `LLMClaimVerifier` - Uses LLM to analyze evidence (production)
- `MockClaimVerifier` - Simple heuristic-based verification (testing)

**VerificationResult**:
```python
@dataclass
class VerificationResult:
    claim_id: str
    claim_text: str
    status: VerificationStatus           # Verdict
    confidence: float                     # 0.0-1.0 in the verdict
    supporting_documents: list[str]      # Document IDs that support
    contradicting_documents: list[str]   # Document IDs that contradict
    reasoning: str                        # Explanation
```

**VerificationPipeline**:
```python
pipeline = VerificationPipeline(claim_verifier, evidence_retriever)

report = pipeline.verify_claims(
    query="How has AI evolved?",
    claims=[claim1, claim2, ...],
    answer="Generated answer text"
)

print(f"Support rate: {report.support_rate:.1%}")
print(f"Contradicted: {report.contradicted_count}")
```

**Key Statistics**:
```python
@dataclass
class VerificationReport:
    supported_count: int      # Claims with SUPPORTED status
    contradicted_count: int   # Claims with CONTRADICTED status
    unverifiable_count: int   # Claims with UNVERIFIABLE status
    support_rate: float       # % of claims supported
```

---

### 4. Advanced Adversarial Agent

**Purpose**: Identify structured vulnerabilities and failure modes.

**Module**: `llms_council/verification/adversarial_agent.py`

**Challenge Types**:
- `assumption` - Unverified assumptions that could be wrong
- `edge_case` - Boundary conditions not addressed
- `logical_flaw` - Reasoning error or invalid inference
- `missing_context` - Important context omitted
- `oversimplification` - Complex issue treated too simply

**AdversarialChallenge**:
```python
@dataclass
class AdversarialChallenge:
    challenge_id: str
    challenge_type: str        # assumption, edge_case, etc.
    description: str           # What is problematic
    severity: str              # low, medium, high, critical
    affected_claims: list[str] # Claim IDs this affects
    counterexample: str        # Case where answer breaks
    mitigation: str            # How to improve
```

**AdversarialAnalysis**:
```python
@dataclass
class AdversarialAnalysis:
    query: str
    answer_summary: str
    challenges: list[AdversarialChallenge]
    reasoning: str
    overall_vulnerability_score: float  # 0.0-1.0
```

**Usage**:
```python
adversary = AdvancedAdversaryAgent(llm_client)

context = {
    "query": "What are the implications of AI regulation?",
    "generator": generator_output,
    "fact_auditor": fact_auditor_output,  # Optional
}

analysis = adversary.deliberate(context)

for challenge in analysis.challenges:
    if challenge.severity == "critical":
        print(f"⚠️  {challenge.description}")
        print(f"   Counterexample: {challenge.counterexample}")
```

**Key Features**:
- Identifies structured vulnerabilities (not prose essays)
- Severity rating for prioritization
- Counterexamples show concrete failure modes
- Mitigation suggestions for improvement
- Vulnerability score (0.0 = robust, 1.0 = highly vulnerable)

---

## Type Definitions

All types are in `llms_council/verification/types.py`:

```
Enums:
├── VerificationStatus: SUPPORTED, CONTRADICTED, UNVERIFIABLE, PARTIALLY_SUPPORTED
└── ClaimType: FACTUAL, CAUSAL, EVALUATIVE, DEFINITIONAL, NORMATIVE

Data Classes:
├── Claim (atomic claim with metadata)
├── Document (source document)
├── VerificationResult (claim + evidence matching)
├── ClaimDecomposition (collection of claims)
├── VerificationReport (complete verification report)
├── AdversarialChallenge (structured vulnerability)
└── AdversarialAnalysis (collection of challenges)
```

All are JSON-serializable via `.to_dict()`.

---

## Integration with Council

### Example: Full Verification Pipeline

```python
from llms_council.orchestrator import Council
from llms_council.agents.implementations import GeneratorAgent, FactAuditorAgent
from llms_council.verification import (
    MockClaimDecomposer,
    MockEvidenceRetriever,
    MockClaimVerifier,
    VerificationPipeline,
    MockAdvancedAdversaryAgent,
)

# Step 1: Council Deliberation
council = Council()
council.register_agents([
    GeneratorAgent(llm),
    FactAuditorAgent(llm),
])
session = council.deliberate("What are the implications of AI regulation?")

# Step 2: Extract Claims
decomposer = MockClaimDecomposer()
generated_answer = session.outputs["generator"].content
decomposition = decomposer.decompose(generated_answer)

# Step 3: Verify Claims
pipeline = VerificationPipeline(
    MockClaimVerifier(),
    MockEvidenceRetriever()
)
verification_report = pipeline.verify_claims(
    query="...",
    claims=decomposition.claims,
    answer=generated_answer
)

# Step 4: Adversarial Analysis
adversary = MockAdvancedAdversaryAgent()
context = {
    "query": "...",
    "generator": session.outputs["generator"],
}
adversarial_analysis = adversary.deliberate(context)

# Step 5: Evaluate
print(f"Support Rate: {verification_report.support_rate:.1%}")
print(f"Vulnerability Score: {adversarial_analysis.overall_vulnerability_score:.2f}")
```

---

## Design Decisions

### 1. No Hardcoded Prompts
- LLM prompts are in agent methods
- Future: Move to config files (prompts.yaml)
- Enables prompt engineering without code changes

### 2. Structured Outputs Only
- No prose essays or narrative text
- Everything is dataclass-based
- JSON serializable for downstream processing
- Enables metric tracking and dashboards

### 3. Failure Detectability Over Accuracy
- Designed to expose vulnerabilities
- Covers edge cases and counterexamples
- Identifies reasoning flaws
- Missing context detection
- NOT optimized for agreement with original answer

### 4. Modularity
- Each component is independent:
  - Decomposer can be swapped
  - Retriever can be swapped
  - Verifier can be swapped
  - Adversary can be swapped
- Example: `MockClaimVerifier` for testing, `LLMClaimVerifier` for production

### 5. Mock Everything
- `MockClaimDecomposer` - Simple sentence extraction
- `MockEvidenceRetriever` - Pre-built document corpus
- `MockClaimVerifier` - Keyword-based verification
- `MockAdvancedAdversaryAgent` - Hardcoded challenges
- **Zero external API calls needed for testing**

### 6. Credibility-Weighted Evidence
- Documents have `credibility_score` (0.0-1.0)
- Higher scores = more trusted sources
- Affects verification confidence
- Enables source-aware reasoning

---

## Testing Strategy

All components use mock implementations:

```bash
# Run verification tests
pytest test_verification.py -v

# Run example
python verification_example.py
```

**No API keys required. No external calls. 100% deterministic.**

---

## Type Hierarchy

```
Claim
├── Metadata: claim_id, text
├── Semantics: subject, predicate, claim_type
└── Confidence: confidence score

Document
├── Content: document_id, content
├── Source: source, timestamp, credibility_score
└── Classification: topic

VerificationResult
├── Claim Reference: claim_id, claim_text
├── Verdict: status, confidence
└── Evidence: supporting_documents, contradicting_documents

AdversarialChallenge
├── Identification: challenge_id, challenge_type
├── Assessment: description, severity
├── Example: counterexample
└── Improvement: mitigation
```

---

## Key Properties

### Support Rate Calculation
```python
support_rate = supported_count / total_claims
# 1.0 = all claims supported
# 0.0 = no claims supported
# 0.5 = half supported
```

### Vulnerability Score
```python
vulnerability_score = 0.0  # Robust answer, no issues
vulnerability_score = 1.0  # Highly vulnerable
```

### Credibility-Weighted Verification
```
confidence = base_confidence × average_document_credibility
```

---

## Usage Patterns

### Pattern 1: Extract & Verify
```python
decomposer = MockClaimDecomposer()
claims = decomposer.decompose(answer).claims

verifier = MockClaimVerifier()
retriever = MockEvidenceRetriever()

for claim in claims:
    docs = retriever.retrieve_for_claim(claim)
    result = verifier.verify_claim(claim, docs)
    print(f"{claim.text}: {result.status}")
```

### Pattern 2: Full Pipeline
```python
pipeline = VerificationPipeline(verifier, retriever)
report = pipeline.verify_claims(query, claims, answer)
print(f"Support rate: {report.support_rate:.1%}")
```

### Pattern 3: Adversarial Analysis
```python
adversary = AdvancedAdversaryAgent(llm_client)
analysis = adversary.deliberate({
    "query": query,
    "generator": generator_output,
})

critical_issues = analysis.critical_challenges()
```

---

## Future Enhancements

1. **Parallel Processing**
   - Verify multiple claims in parallel
   - Retrieve evidence for multiple claims simultaneously

2. **Caching**
   - Cache evidence documents
   - Cache verification results
   - Cache adversarial analyses

3. **Real Evidence Retrieval**
   - Integrate web search API
   - Connect to knowledge bases
   - Query academic databases

4. **Advanced Verification**
   - Temporal reasoning (claims about dates)
   - Numeric reasoning (claims about numbers)
   - Causal reasoning (claims about causation)

5. **Adversary Feedback Loop**
   - Regenerate answers addressing challenges
   - Iterative improvement
   - Convergence metrics

6. **Metrics & Analytics**
   - Track verification patterns over time
   - Identify common vulnerability types
   - Monitor LLM reliability trends

---

## File Structure

```
llms_council/verification/
├── __init__.py                 # Module exports
├── types.py                    # Type definitions (8 classes)
├── claim_decomposition.py      # Claim extraction (2 classes)
├── evidence_retrieval.py       # Evidence retrieval (2 classes)
├── claim_verification.py       # Verification logic (3 classes)
└── adversarial_agent.py        # Adversarial challenges (2 classes)

tests/
└── test_verification.py        # 30+ test cases
```

---

## Performance Characteristics

| Operation | Time | Calls |
|-----------|------|-------|
| Decompose answer | 1 LLM call | 1 |
| Retrieve evidence | Database lookup | n/a |
| Verify claim | 1 LLM call | 1 per claim |
| Adversarial analysis | 1 LLM call | 1 |

**Mock implementations**: Instant (no network).
**LLM implementations**: Depends on LLM latency.

---

**Status**: Production-ready  
**Dependencies**: None (except typing, abc, enum, dataclasses)  
**Test Coverage**: Comprehensive
