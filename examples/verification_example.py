"""Example: Verification and challenge layer in action."""

from llms_council.agents.implementations import FactAuditorAgent, GeneratorAgent
from llms_council.llm import MockLLMClient
from llms_council.orchestrator import Council
from llms_council.verification import (
    MockAdvancedAdversaryAgent,
    MockClaimDecomposer,
    MockClaimVerifier,
    MockEvidenceRetriever,
    VerificationPipeline,
)


def main():
    """Run complete verification example."""

    print("=" * 70)
    print("LLMs Council - Verification & Challenge Layer Example")
    print("=" * 70)

    # Initialize LLM client (mock for demo)
    llm = MockLLMClient()

    # ========== Part 1: Council Deliberation ==========
    print("\n" + "=" * 70)
    print("PART 1: Council Deliberation (Generator → Fact Auditor)")
    print("=" * 70)

    council = Council()
    council.register_agents([
        GeneratorAgent(llm),
        FactAuditorAgent(llm),
    ])

    query = "What are the implications of AI regulation on innovation?"
    session = council.deliberate(query)

    generator_output = session.outputs.get("generator")
    generated_answer = generator_output.content if generator_output else ""

    print(f"\nQuery: {query}")
    print(f"\nGenerated Answer (first 150 chars):\n{generated_answer[:150]}...\n")

    # ========== Part 2: Claim Decomposition ==========
    print("=" * 70)
    print("PART 2: Claim Decomposition")
    print("=" * 70)

    decomposer = MockClaimDecomposer()
    decomposition = decomposer.decompose(generated_answer)

    print(f"\nExtracted {len(decomposition.claims)} claims:")
    for claim in decomposition.claims:
        print(f"  [{claim.claim_id}] {claim.claim_type.value.upper()}")
        print(f"       Text: {claim.text}")
        print(f"       Subject: {claim.subject}")
        print(f"       Confidence: {claim.confidence:.2f}\n")

    # ========== Part 3: Claim Verification ==========
    print("=" * 70)
    print("PART 3: Claim Verification Against Evidence")
    print("=" * 70)

    evidence_retriever = MockEvidenceRetriever()
    claim_verifier = MockClaimVerifier()

    pipeline = VerificationPipeline(claim_verifier, evidence_retriever)
    verification_report = pipeline.verify_claims(
        query=query,
        claims=decomposition.claims,
        answer=generated_answer,
    )

    print("\nVerification Results:")
    print(f"  Total Claims: {verification_report.total_claims}")
    print(f"  Supported: {verification_report.supported_count}")
    print(f"  Contradicted: {verification_report.contradicted_count}")
    print(f"  Unverifiable: {verification_report.unverifiable_count}")
    print(f"  Support Rate: {verification_report.support_rate:.1%}")

    print("\nDetailed Results:")
    for result in verification_report.verification_results:
        print(f"  [{result.claim_id}] {result.status.value.upper()}")
        print(f"       Claim: {result.claim_text}")
        print(f"       Confidence: {result.confidence:.2f}")
        if result.supporting_documents:
            print(f"       Supporting docs: {result.supporting_documents}")
        if result.contradicting_documents:
            print(f"       Contradicting docs: {result.contradicting_documents}")
        print()

    # ========== Part 4: Adversarial Analysis ==========
    print("=" * 70)
    print("PART 4: Advanced Adversarial Analysis")
    print("=" * 70)

    adversary = MockAdvancedAdversaryAgent()
    adversarial_context = {
        "query": query,
        "generator": generator_output,
    }
    adversarial_analysis = adversary.deliberate(adversarial_context)

    print("\nAdversarial Challenges:")
    print(f"  Overall Vulnerability Score: {adversarial_analysis.overall_vulnerability_score:.2f}/1.0")
    print(f"  Total Challenges: {len(adversarial_analysis.challenges)}\n")

    for challenge in adversarial_analysis.challenges:
        print(f"  [{challenge.challenge_id}] {challenge.challenge_type.upper()}")
        print(f"       Severity: {challenge.severity.upper()}")
        print(f"       Description: {challenge.description}")
        if challenge.counterexample:
            print(f"       Counterexample: {challenge.counterexample}")
        if challenge.mitigation:
            print(f"       Mitigation: {challenge.mitigation}")
        print()

    critical_count = len(adversarial_analysis.critical_challenges())
    if critical_count > 0:
        print(f"⚠️  {critical_count} CRITICAL challenge(s) identified!\n")

    # ========== Part 5: Summary ==========
    print("=" * 70)
    print("SUMMARY - Verification Layer Insights")
    print("=" * 70)

    print(f"""
Claim Verification:
  - {verification_report.supported_count} claims supported by evidence
  - {verification_report.contradicted_count} claims contradicted
  - {verification_report.unverifiable_count} claims cannot be verified
  - Support rate: {verification_report.support_rate:.1%}

Adversarial Analysis:
  - {len(adversarial_analysis.challenges)} vulnerabilities identified
  - Vulnerability score: {adversarial_analysis.overall_vulnerability_score:.2f}/1.0
  - Critical issues: {critical_count}

Integration Points:
  ✓ Claim decomposition from generated answer
  ✓ Evidence retrieval for claim verification
  ✓ Structured verification results (no prose)
  ✓ Advanced adversarial challenges (structured)
  ✓ Failure detectability optimized
  ✓ Mock implementation for testing (no real API calls)
""")

    print("=" * 70)


if __name__ == "__main__":
    main()
