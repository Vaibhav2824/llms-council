"""Tests for verification and challenge layer."""

import pytest

from llms_council.verification import (
    AdversarialChallenge,
    Claim,
    ClaimType,
    Document,
    MockAdvancedAdversaryAgent,
    MockClaimDecomposer,
    MockClaimVerifier,
    MockEvidenceRetriever,
    VerificationPipeline,
    VerificationStatus,
)


class TestClaimDecomposition:
    """Test claim decomposition functionality."""

    def test_mock_claim_decomposer(self):
        """Test mock claim decomposer extracts claims."""
        decomposer = MockClaimDecomposer()

        text = "AI has evolved significantly. Machine learning is powerful. Regulation affects innovation."
        result = decomposer.decompose(text)

        assert result.original_text == text
        assert len(result.claims) > 0
        assert result.extraction_confidence > 0

    def test_claim_structure(self):
        """Test claim has required fields."""
        decomposer = MockClaimDecomposer()
        result = decomposer.decompose("Test claim here")

        if result.claims:
            claim = result.claims[0]
            assert claim.claim_id is not None
            assert claim.text is not None
            assert claim.claim_type in ClaimType
            assert 0 <= claim.confidence <= 1.0

    def test_claim_to_dict(self):
        """Test claim serialization."""
        claim = Claim(
            claim_id="test_1",
            text="AI is transformative",
            claim_type=ClaimType.FACTUAL,
            confidence=0.9,
            subject="AI",
            predicate="transformative",
        )

        data = claim.to_dict()
        assert data["claim_id"] == "test_1"
        assert data["text"] == "AI is transformative"
        assert data["claim_type"] == "factual"


class TestEvidenceRetrieval:
    """Test evidence retrieval functionality."""

    def test_mock_evidence_retriever(self):
        """Test mock evidence retriever returns documents."""
        retriever = MockEvidenceRetriever()
        documents = retriever.retrieve("AI regulation")

        assert len(documents) > 0
        assert all(isinstance(doc, Document) for doc in documents)

    def test_document_structure(self):
        """Test document has required fields."""
        retriever = MockEvidenceRetriever()
        documents = retriever.retrieve("regulation")

        if documents:
            doc = documents[0]
            assert doc.document_id is not None
            assert doc.content is not None
            assert doc.source is not None
            assert doc.timestamp is not None
            assert 0 <= doc.credibility_score <= 1.0

    def test_claim_based_retrieval(self):
        """Test retrieve documents for specific claim."""
        retriever = MockEvidenceRetriever()
        claim = Claim(
            claim_id="test",
            text="Regulation affects innovation",
            subject="Regulation",
            predicate="affects innovation",
        )

        documents = retriever.retrieve_for_claim(claim)
        assert len(documents) > 0

    def test_document_to_dict(self):
        """Test document serialization."""
        doc = Document(
            document_id="doc_1",
            content="Test content",
            source="Test Source",
            timestamp="2025-01-20",
            credibility_score=0.85,
        )

        data = doc.to_dict()
        assert data["document_id"] == "doc_1"
        assert data["source"] == "Test Source"
        assert data["credibility_score"] == 0.85


class TestClaimVerification:
    """Test claim verification functionality."""

    def test_mock_claim_verifier(self):
        """Test mock claim verifier produces results."""
        verifier = MockClaimVerifier()
        claim = Claim(
            claim_id="test",
            text="AI has evolved since the 1950s",
            claim_type=ClaimType.FACTUAL,
        )

        retriever = MockEvidenceRetriever()
        documents = retriever.retrieve("AI history")

        result = verifier.verify_claim(claim, documents)

        assert result.claim_id == claim.claim_id
        assert result.status in VerificationStatus
        assert 0 <= result.confidence <= 1.0

    def test_verification_result_structure(self):
        """Test verification result fields."""
        verifier = MockClaimVerifier()
        claim = Claim(claim_id="c1", text="Test claim")
        retriever = MockEvidenceRetriever()
        docs = retriever.retrieve("test")

        result = verifier.verify_claim(claim, docs)

        assert result.claim_text == claim.text
        assert isinstance(result.supporting_documents, list)
        assert isinstance(result.contradicting_documents, list)

    def test_verification_pipeline(self):
        """Test complete verification pipeline."""
        verifier = MockClaimVerifier()
        retriever = MockEvidenceRetriever()
        pipeline = VerificationPipeline(verifier, retriever)

        claims = [
            Claim(claim_id="c1", text="AI has evolved"),
            Claim(claim_id="c2", text="Regulation affects innovation"),
        ]

        report = pipeline.verify_claims(
            query="How has AI evolved?",
            claims=claims,
            answer="AI has evolved significantly over time",
        )

        assert report.total_claims == 2
        assert len(report.verification_results) == 2
        assert report.supported_count >= 0
        assert report.contradicted_count >= 0
        assert report.unverifiable_count >= 0

    def test_verification_report_stats(self):
        """Test verification report calculations."""
        from llms_council.verification import VerificationReport, VerificationResult

        results = [
            VerificationResult(
                claim_id="c1",
                claim_text="Test",
                status=VerificationStatus.SUPPORTED,
                confidence=0.9,
            ),
            VerificationResult(
                claim_id="c2",
                claim_text="Test 2",
                status=VerificationStatus.UNVERIFIABLE,
                confidence=0.5,
            ),
        ]

        report = VerificationReport(
            query="Test",
            generated_answer="Test answer",
            total_claims=2,
            verification_results=results,
        )

        assert report.supported_count == 1
        assert report.unverifiable_count == 1
        assert report.support_rate == 0.5


class TestAdversarialAnalysis:
    """Test adversarial analysis functionality."""

    def test_mock_adversary_agent(self):
        """Test mock adversary agent produces analysis."""
        agent = MockAdvancedAdversaryAgent()
        context = {"query": "Test question"}

        analysis = agent.deliberate(context)

        assert analysis.query == "Test question"
        assert len(analysis.challenges) > 0
        assert 0 <= analysis.overall_vulnerability_score <= 1.0

    def test_adversarial_challenge_structure(self):
        """Test challenge has required fields."""
        challenge = AdversarialChallenge(
            challenge_id="ch1",
            challenge_type="assumption",
            description="Test assumption",
            severity="high",
        )

        assert challenge.challenge_id == "ch1"
        assert challenge.challenge_type == "assumption"
        assert challenge.severity == "high"

    def test_adversarial_analysis_structure(self):
        """Test adversarial analysis fields."""
        from llms_council.verification import AdversarialAnalysis

        challenges = [
            AdversarialChallenge(
                challenge_id="ch1",
                challenge_type="edge_case",
                description="Edge case identified",
                severity="medium",
            )
        ]

        analysis = AdversarialAnalysis(
            query="Test",
            answer_summary="Summary",
            challenges=challenges,
            overall_vulnerability_score=0.6,
        )

        assert analysis.query == "Test"
        assert len(analysis.challenges) == 1
        assert analysis.overall_vulnerability_score == 0.6

    def test_critical_challenges(self):
        """Test filtering for critical challenges."""
        from llms_council.verification import AdversarialAnalysis

        challenges = [
            AdversarialChallenge(
                challenge_id="ch1",
                challenge_type="assumption",
                description="Test",
                severity="low",
            ),
            AdversarialChallenge(
                challenge_id="ch2",
                challenge_type="logical_flaw",
                description="Test",
                severity="critical",
            ),
        ]

        analysis = AdversarialAnalysis(
            query="Test",
            answer_summary="Summary",
            challenges=challenges,
        )

        critical = analysis.critical_challenges()
        assert len(critical) == 1
        assert critical[0].challenge_id == "ch2"

    def test_adversarial_challenge_to_dict(self):
        """Test challenge serialization."""
        challenge = AdversarialChallenge(
            challenge_id="ch1",
            challenge_type="assumption",
            description="Unverified assumption",
            severity="high",
            counterexample="In context X, the opposite is true",
            mitigation="Add conditional qualifications",
        )

        data = challenge.to_dict()
        assert data["challenge_id"] == "ch1"
        assert data["challenge_type"] == "assumption"
        assert data["severity"] == "high"
        assert data["counterexample"] is not None


class TestIntegration:
    """Integration tests for full verification pipeline."""

    def test_end_to_end_verification(self):
        """Test complete verification flow."""
        # Decompose
        decomposer = MockClaimDecomposer()
        decomposition = decomposer.decompose("AI affects innovation. Regulation is important.")

        assert len(decomposition.claims) > 0

        # Verify
        verifier = MockClaimVerifier()
        retriever = MockEvidenceRetriever()
        pipeline = VerificationPipeline(verifier, retriever)

        report = pipeline.verify_claims(
            query="AI and regulation",
            claims=decomposition.claims,
            answer="Test answer",
        )

        assert report.total_claims == len(decomposition.claims)
        assert len(report.verification_results) > 0

    def test_end_to_end_adversarial(self):
        """Test complete adversarial analysis."""
        from llms_council.agents.implementations import GeneratorAgent
        from llms_council.llm import MockLLMClient

        # Generate
        llm = MockLLMClient()
        generator = GeneratorAgent(llm)
        gen_output = generator.deliberate({"query": "Test question"})

        # Adversarial analysis
        adversary = MockAdvancedAdversaryAgent()
        context = {
            "query": "Test question",
            "generator": gen_output,
        }
        analysis = adversary.deliberate(context)

        assert len(analysis.challenges) > 0
        assert analysis.overall_vulnerability_score >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
