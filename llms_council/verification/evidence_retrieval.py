"""Evidence retrieval - abstract interface and mock implementation."""
from abc import ABC, abstractmethod

from .types import Claim, Document


class EvidenceRetriever(ABC):
    """Abstract interface for retrieving evidence documents."""

    @abstractmethod
    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query (claim text or related keywords)
            limit: Maximum number of documents to return

        Returns:
            List of Document objects
        """
        pass

    @abstractmethod
    def retrieve_for_claim(self, claim: Claim, limit: int = 5) -> list[Document]:
        """
        Retrieve documents relevant to a specific claim.

        Args:
            claim: The Claim to find evidence for
            limit: Maximum number of documents to return

        Returns:
            List of Document objects
        """
        pass


class MockEvidenceRetriever(EvidenceRetriever):
    """Mock evidence retriever using simulated documents."""

    def __init__(self):
        """Initialize with mock document corpus."""
        self.documents = self._build_mock_corpus()

    def _build_mock_corpus(self) -> list[Document]:
        """Create a simulated document corpus."""
        return [
            Document(
                document_id="doc_1",
                content="Artificial intelligence has evolved significantly since the 1950s. Machine learning and deep learning are key subfields. AI systems can now perform complex tasks.",
                source="Academic Paper",
                timestamp="2024-01-15",
                credibility_score=0.95,
                topic="AI History",
            ),
            Document(
                document_id="doc_2",
                content="Regulation of AI is still developing globally. Europe's AI Act represents one approach. Different countries have different regulatory frameworks.",
                source="Policy Report",
                timestamp="2025-06-20",
                credibility_score=0.85,
                topic="AI Regulation",
            ),
            Document(
                document_id="doc_3",
                content="Innovation in AI has slowed due to increased regulation. Companies report compliance costs. Some startups have relocated to less-regulated jurisdictions.",
                source="News Article",
                timestamp="2025-11-10",
                credibility_score=0.70,
                topic="Regulation Impact",
            ),
            Document(
                document_id="doc_4",
                content="However, regulation can also drive innovation in safety and interpretability. Regulatory requirements push for better alignment practices.",
                source="Blog Post",
                timestamp="2025-12-01",
                credibility_score=0.65,
                topic="Regulation Benefits",
            ),
            Document(
                document_id="doc_5",
                content="Open-source AI development has accelerated despite regulatory concerns. Community models continue to improve rapidly.",
                source="Technical Forum",
                timestamp="2025-10-15",
                credibility_score=0.72,
                topic="Open Source",
            ),
            Document(
                document_id="doc_6",
                content="Studies show mixed evidence on regulation's impact on innovation metrics. Some metrics improved, others declined depending on measurement.",
                source="Research Study",
                timestamp="2025-09-01",
                credibility_score=0.88,
                topic="Research Evidence",
            ),
        ]

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """
        Retrieve documents by keyword matching.

        Args:
            query: Search query
            limit: Number of documents to return

        Returns:
            Relevant documents
        """
        query_lower = query.lower()
        scored_docs = []

        for doc in self.documents:
            # Simple relevance scoring based on keyword overlap
            content_lower = doc.content.lower()
            topic_lower = (doc.topic or "").lower()

            score = 0.0
            # Check if query terms appear in content
            for term in query_lower.split():
                if len(term) > 3:  # Only meaningful terms
                    if term in content_lower:
                        score += 0.3
                    if term in topic_lower:
                        score += 0.5

            if score > 0:
                scored_docs.append((doc, score))

        # Sort by relevance and apply credibility boost
        scored_docs.sort(
            key=lambda x: x[1] * x[0].credibility_score, reverse=True
        )

        return [doc for doc, _ in scored_docs[:limit]]

    def retrieve_for_claim(self, claim: Claim, limit: int = 5) -> list[Document]:
        """
        Retrieve documents relevant to a claim.

        Args:
            claim: The claim to find evidence for
            limit: Number of documents to return

        Returns:
            Relevant documents
        """
        # Use claim text and subject as query
        query = f"{claim.text} {claim.subject or ''}"
        return self.retrieve(query, limit)
