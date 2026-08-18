# Integration Guide: Verification Layer with Council

This guide shows how to integrate the verification and challenge layer with the existing LLMs Council framework.

---

## Overview

The LLMs Council framework has two main phases:

**Phase 1 (Foundation)**: Generator → Fact Auditor → Adversary → Uncertainty Estimator → Judge  
**Phase 2 (Verification)**: Claim Decomposition → Evidence Retrieval → Claim Verification → Advanced Adversary

This guide shows how to combine them.

---

## Architecture Diagram

```
User Query
    ↓
┌─────────────────────────────────────────────┐
│          PHASE 1: Council Deliberation      │
├─────────────────────────────────────────────┤
│  Generator → Fact Auditor → Adversary      │
│  ↓          ↓                ↓              │
│ Generates  Audits         Challenges       │
│  Answer    Claims         Reasoning        │
└─────────────────────────────────────────────┘
    ↓
Generated Answer
    ↓
┌─────────────────────────────────────────────┐
│        PHASE 2: Verification Layer         │
├─────────────────────────────────────────────┤
│ Claim Decomp → Evidence → Verification    │
│     ↓           ↓            ↓             │
│  Extracts    Retrieves    Matches         │
│  Claims      Evidence     Claims→Docs     │
└─────────────────────────────────────────────┘
    ↓
Verification Report
    ↓
┌─────────────────────────────────────────────┐
│        PHASE 2: Adversarial Analysis        │
├─────────────────────────────────────────────┤
│      Advanced Adversary Agent               │
│      ↓                                       │
│  Identifies Vulnerabilities                │
│  (Assumptions, Edge Cases, Flaws)          │
└─────────────────────────────────────────────┘
    ↓
Adversarial Analysis
    ↓
┌─────────────────────────────────────────────┐
│       Judge: Risk-Aware Decision            │
├─────────────────────────────────────────────┤
│  Support Rate + Vulnerability Score        │
│  + Adversarial Challenges                  │
│  → Recommendation                          │
└─────────────────────────────────────────────┘
    ↓
Final Decision
```

---

## Complete Integration Example

### Setup

```python
from llms_council.orchestrator import Council
from llms_council.agents.implementations import (
    GeneratorAgent,
    FactAuditorAgent,
    AdversaryAgent,
    UncertaintyEstimatorAgent,
    JudgeAgent,
)
from llms_council.llm.client import MockLLMClient

from llms_council.verification import (
    MockClaimDecomposer,
    MockEvidenceRetriever,
    MockClaimVerifier,
    VerificationPipeline,
    MockAdvancedAdversaryAgent,
)

# Initialize LLM client (mock for demo)
llm_client = MockLLMClient()

# Initialize council
council = Council()
council.register_agents([
    GeneratorAgent(llm_client),
    FactAuditorAgent(llm_client),
    AdversaryAgent(llm_client),
    UncertaintyEstimatorAgent(llm_client),
    JudgeAgent(llm_client),
])

# Initialize verification components
decomposer = MockClaimDecomposer()
retriever = MockEvidenceRetriever()
verifier = MockClaimVerifier()
pipeline = VerificationPipeline(verifier, retriever)
advanced_adversary = MockAdvancedAdversaryAgent()
```

### Main Execution

```python
def integrated_reasoning(query: str) -> dict:
    """
    Complete reasoning pipeline: Council → Verification → Judgment
    """
    
    print(f"\n{'='*70}")
    print(f"QUERY: {query}")
    print(f"{'='*70}\n")
    
    # ===== PHASE 1: Council Deliberation =====
    print("PHASE 1: Council Deliberation")
    print("-" * 70)
    
    session = council.deliberate(query)
    
    generator_output = session.outputs.get("generator")
    fact_auditor_output = session.outputs.get("fact_auditor")
    adversary_output = session.outputs.get("adversary")
    
    generated_answer = generator_output.content if generator_output else ""
    
    print(f"✓ Generator produced answer ({len(generated_answer)} chars)")
    print(f"✓ Fact Auditor reviewed ({fact_auditor_output.confidence if fact_auditor_output else 'N/A'})")
    print(f"✓ Adversary identified challenges")
    
    # ===== PHASE 2: Claim Decomposition =====
    print("\nPHASE 2: Claim Decomposition")
    print("-" * 70)
    
    decomposition = decomposer.decompose(generated_answer)
    
    print(f"✓ Extracted {len(decomposition.claims)} atomic claims")
    for claim in decomposition.claims[:3]:  # Show first 3
        print(f"  - [{claim.claim_id}] {claim.text[:60]}...")
    
    # ===== PHASE 3: Claim Verification =====
    print("\nPHASE 3: Claim Verification")
    print("-" * 70)
    
    verification_report = pipeline.verify_claims(
        query=query,
        claims=decomposition.claims,
        answer=generated_answer
    )
    
    print(f"✓ Support Rate: {verification_report.support_rate:.1%}")
    print(f"  - Supported: {verification_report.supported_count}")
    print(f"  - Contradicted: {verification_report.contradicted_count}")
    print(f"  - Unverifiable: {verification_report.unverifiable_count}")
    
    # ===== PHASE 4: Adversarial Analysis =====
    print("\nPHASE 4: Advanced Adversarial Analysis")
    print("-" * 70)
    
    context = {
        "query": query,
        "generator": generator_output,
        "fact_auditor": fact_auditor_output,
        "adversary": adversary_output,
    }
    
    adversarial_analysis = advanced_adversary.deliberate(context)
    
    print(f"✓ Vulnerability Score: {adversarial_analysis.overall_vulnerability_score:.2f}/1.0")
    print(f"✓ Challenges Identified: {len(adversarial_analysis.challenges)}")
    for challenge in adversarial_analysis.challenges[:3]:
        severity_emoji = {"low": "🟡", "medium": "🟠", "high": "🔴", "critical": "⚫"}
        print(f"  {severity_emoji.get(challenge.severity, '?')} [{challenge.challenge_type}] {challenge.description[:50]}...")
    
    # ===== Final Judgment =====
    print("\nFINAL JUDGMENT")
    print("-" * 70)
    
    # Combine all signals
    confidence_score = (
        (verification_report.support_rate * 0.5) +  # 50% weight on support
        ((1.0 - adversarial_analysis.overall_vulnerability_score) * 0.5)  # 50% on robustness
    )
    
    recommendation = "HIGH CONFIDENCE" if confidence_score > 0.7 else \
                     "MODERATE CONFIDENCE" if confidence_score > 0.5 else \
                     "LOW CONFIDENCE"
    
    print(f"✓ Combined Confidence Score: {confidence_score:.2f}")
    print(f"✓ Recommendation: {recommendation}")
    
    critical_challenges = adversarial_analysis.critical_challenges()
    if critical_challenges:
        print(f"⚠️  CRITICAL ISSUES: {len(critical_challenges)}")
        for challenge in critical_challenges:
            print(f"   - {challenge.description}")
            print(f"     Mitigation: {challenge.mitigation}")
    
    # Return comprehensive result
    return {
        "query": query,
        "generated_answer": generated_answer,
        "decomposition": decomposition,
        "verification_report": verification_report,
        "adversarial_analysis": adversarial_analysis,
        "confidence_score": confidence_score,
        "recommendation": recommendation,
    }


# Run the integrated pipeline
result = integrated_reasoning("What are the implications of AI regulation on innovation?")
```

---

## Module-by-Module Integration

### 1. Standalone Verification

```python
# Use verification without council
query = "Is AI regulation beneficial?"
answer = "Yes, because it ensures safety..."

decomposer = MockClaimDecomposer()
claims = decomposer.decompose(answer).claims

pipeline = VerificationPipeline(
    MockClaimVerifier(),
    MockEvidenceRetriever()
)

report = pipeline.verify_claims(query, claims, answer)
print(f"Support Rate: {report.support_rate:.1%}")
```

### 2. Standalone Adversarial Analysis

```python
# Use adversary without council
adversary = MockAdvancedAdversaryAgent()

analysis = adversary.deliberate({
    "query": "Is AI regulation beneficial?",
    "generator": {"content": "Yes, because..."},
})

for challenge in analysis.challenges:
    print(f"{challenge.severity}: {challenge.description}")
```

### 3. Verification with Original Adversary

```python
# Use Phase 1 adversary for reasoning flaws
# Use Phase 2 adversary for evidence vulnerabilities

session = council.deliberate(query)

# Original Adversary: Challenges reasoning
adversary_output = session.outputs["adversary"]

# Advanced Adversary: Challenges evidence
advanced_analysis = advanced_adversary.deliberate({
    "query": query,
    "generator": session.outputs["generator"],
})

# Combine both
print("Reasoning Challenges:", adversary_output.challenges)
print("Evidence Vulnerabilities:", len(advanced_analysis.challenges))
```

### 4. Pipeline with Custom Components

```python
# Swap any component with custom implementation
from llms_council.verification import ClaimDecomposer, EvidenceRetriever

class CustomDecomposer(ClaimDecomposer):
    def decompose(self, text: str):
        # Custom logic here
        pass

class CustomRetriever(EvidenceRetriever):
    def retrieve(self, query: str, limit: int = 5):
        # Custom logic here
        pass

# Use in pipeline
pipeline = VerificationPipeline(
    verifier=MockClaimVerifier(),
    retriever=CustomRetriever()  # Your custom retriever
)

# Works exactly the same
report = pipeline.verify_claims(query, claims, answer)
```

---

## Data Flow Diagrams

### Flow 1: Query → Answer → Verification

```
User Input: "What are implications of AI regulation?"
    ↓
Council.deliberate(query)
    ├→ Generator: Produces answer
    ├→ FactAuditor: Audits claims
    ├→ Adversary: Questions reasoning
    └→ Result: GeneratorOutput
    ↓
Decomposer.decompose(answer)
    └→ Result: ClaimDecomposition [Claim1, Claim2, ...]
    ↓
VerificationPipeline.verify_claims(claims, answer)
    ├→ Retriever: Get evidence for each claim
    ├→ Verifier: Match claims to evidence
    └→ Result: VerificationReport {support_rate, counts}
    ↓
AdvancedAdversary.deliberate(context)
    └→ Result: AdversarialAnalysis {challenges, score}
    ↓
Judge: Combine signals → Recommendation
```

### Flow 2: Integrated Decision Making

```
Question
├─ PHASE 1: Council Deliberation
│  └─ Multiple perspectives (5 agents)
│
├─ PHASE 2: Evidence-Based Verification
│  ├─ Claim Decomposition (what was claimed?)
│  ├─ Evidence Retrieval (what evidence exists?)
│  ├─ Claim Verification (do claims match evidence?)
│  └─ Verification Report (support rate)
│
├─ PHASE 3: Advanced Adversarial Analysis
│  ├─ Assumption Detection
│  ├─ Edge Case Identification
│  ├─ Logical Flaw Detection
│  └─ Context Analysis
│
└─ PHASE 4: Integrated Judgment
   ├─ Council confidence
   ├─ Evidence support rate
   ├─ Vulnerability score
   └─ Final recommendation
```

---

## Switching Between Implementations

### For Testing (All Mock)

```python
decomposer = MockClaimDecomposer()
retriever = MockEvidenceRetriever()
verifier = MockClaimVerifier()
adversary = MockAdvancedAdversaryAgent()
```

**Characteristics**:
- Zero API calls
- Deterministic results
- Fast execution (<100ms)
- Perfect for unit tests and development

### For Production (Mix and Match)

```python
# LLM-based verification, mock retrieval
decomposer = LLMClaimDecomposer(llm_client)
retriever = MockEvidenceRetriever()  # Or real API
verifier = LLMClaimVerifier(llm_client)
adversary = AdvancedAdversaryAgent(llm_client)
```

**Characteristics**:
- Real LLM reasoning
- Can integrate real evidence sources
- Slower (depends on LLM latency)
- More expensive (API calls)

### Gradual Migration

```python
# Start with mock for development
pipeline = VerificationPipeline(
    MockClaimVerifier(),
    MockEvidenceRetriever()
)

# Later: Upgrade verifier to LLM
pipeline = VerificationPipeline(
    LLMClaimVerifier(llm_client),  # Upgraded
    MockEvidenceRetriever()
)

# Later: Upgrade retriever
pipeline = VerificationPipeline(
    LLMClaimVerifier(llm_client),
    RealEvidenceRetriever(search_api)  # Your implementation
)
```

---

## Performance Considerations

### Latency

| Operation | Mock | LLM (GPT-4) | Real Search |
|-----------|------|-----------|-----------|
| Decompose | 1ms | 1-3s | N/A |
| Retrieve Evidence | 10ms | N/A | 2-5s |
| Verify Claim | 5ms | 1-2s per claim | N/A |
| Adversarial Analysis | 15ms | 2-4s | N/A |
| **Total (5 claims)** | **100ms** | **10-20s** | **15-35s** |

### Cost

- **Mock**: Free
- **LLM (GPT-4)**: ~$0.01-0.05 per query
- **Search API**: $0.01-0.10 per query

### Scaling Strategy

1. **Development**: All mock (fast, free)
2. **Testing**: Mostly mock, occasional LLM spot checks
3. **Production (Low Volume)**: LLM-based everything
4. **Production (High Volume)**: Cache results, batch processing

---

## Common Patterns

### Pattern 1: Quality Assurance

```python
def quality_check(query: str, answer: str) -> bool:
    """Check if answer meets minimum quality standards."""
    
    decomp = decomposer.decompose(answer)
    report = pipeline.verify_claims(query, decomp.claims, answer)
    analysis = adversary.deliberate({"query": query, "generator": answer})
    
    return (
        report.support_rate >= 0.6 and  # At least 60% supported
        analysis.overall_vulnerability_score <= 0.5  # Not too vulnerable
    )
```

### Pattern 2: Progressive Refinement

```python
def refine_answer(query: str, initial_answer: str) -> str:
    """Iteratively improve answer based on verification feedback."""
    
    current_answer = initial_answer
    
    for iteration in range(3):  # Up to 3 refinements
        decomp = decomposer.decompose(current_answer)
        report = pipeline.verify_claims(query, decomp.claims, current_answer)
        analysis = adversary.deliberate({
            "query": query,
            "generator": current_answer,
        })
        
        if report.support_rate > 0.8 and analysis.overall_vulnerability_score < 0.3:
            break  # Good enough
        
        # Regenerate with feedback
        feedback = {
            "unsupported_claims": [
                claim for claim in decomp.claims
                if claim.verification_status == "UNVERIFIABLE"
            ],
            "top_vulnerabilities": analysis.critical_challenges(),
        }
        
        current_answer = generator.generate(query, feedback=feedback)
    
    return current_answer
```

### Pattern 3: Confidence-Based Routing

```python
def process_with_confidence_level(query: str, answer: str):
    """Handle high/medium/low confidence answers differently."""
    
    report = pipeline.verify_claims(query, decomp.claims, answer)
    analysis = adversary.deliberate({"query": query, "generator": answer})
    
    confidence = (report.support_rate + (1 - analysis.overall_vulnerability_score)) / 2
    
    if confidence > 0.75:
        # High confidence: Use directly
        return {"action": "use_directly", "answer": answer}
    elif confidence > 0.50:
        # Medium confidence: Flag for review
        return {
            "action": "flag_for_review",
            "answer": answer,
            "reasons": analysis.critical_challenges(),
        }
    else:
        # Low confidence: Require human review
        return {
            "action": "require_human_review",
            "concerns": {
                "support_rate": report.support_rate,
                "vulnerabilities": len(analysis.challenges),
            },
        }
```

---

## Testing the Integration

### Unit Test Example

```python
import pytest
from llms_council.orchestrator import Council
from llms_council.verification import VerificationPipeline, MockAdvancedAdversaryAgent

def test_integrated_verification():
    """Test verification with council output."""
    
    # Setup
    council = Council()
    council.register_agents([GeneratorAgent(MockLLMClient())])
    
    pipeline = VerificationPipeline(
        MockClaimVerifier(),
        MockEvidenceRetriever()
    )
    
    # Execute
    session = council.deliberate("What is AI?")
    answer = session.outputs["generator"].content
    
    decomp = decomposer.decompose(answer)
    report = pipeline.verify_claims("What is AI?", decomp.claims, answer)
    
    # Assert
    assert report.support_rate >= 0.0
    assert report.supported_count + report.contradicted_count + report.unverifiable_count == len(decomp.claims)
```

---

## Troubleshooting

### Issue: Low Support Rate

**Symptoms**: `report.support_rate < 0.5`

**Causes**:
- Claims are too specific (evidence too general)
- Evidence corpus doesn't match domain
- Verifier too strict

**Solutions**:
1. Check claim decomposition (are claims reasonable?)
2. Verify evidence retrieval (does corpus have relevant docs?)
3. Lower verification threshold
4. Add domain-specific documents

### Issue: High Vulnerability Score

**Symptoms**: `analysis.overall_vulnerability_score > 0.7`

**Causes**:
- Many assumptions in answer
- Missing important context
- Edge cases not addressed

**Solutions**:
1. Regenerate with mitigation suggestions
2. Add more context to answer
3. Use more specific claims
4. Acknowledge limitations

### Issue: Inconsistent Results

**Symptoms**: Same query gives different results

**Causes**:
- Using LLM-based components (non-deterministic)
- Evidence retrieval includes randomness
- Wrong mock implementation

**Solutions**:
1. Seed LLM with temperature=0 for determinism
2. Use mock implementations for testing
3. Add logging to debug

---

## Summary

The complete integration combines:

1. **Council Deliberation** (Phase 1) for generating answers with multiple perspectives
2. **Claim Decomposition** to extract atomic claims
3. **Evidence Verification** to check claims against evidence
4. **Adversarial Analysis** to identify vulnerabilities
5. **Integrated Judgment** to make confident, risk-aware decisions

All components are modular and swappable, allowing gradual migration from mock to real implementations.

---

**Next Steps**:
1. Copy `integration_example.py` as template
2. Customize for your domain
3. Start with all mock (no API costs)
4. Gradually upgrade components
5. Monitor quality metrics
6. Iterate and improve
