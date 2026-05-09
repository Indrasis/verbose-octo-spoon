"""Tests for retrieval."""

from app.retrieval.retriever import RetrievedChunk, retrieve


class FakeVectorStore:
    """Small fake vector store for retrieval tests."""

    def query(
        self,
        query: str,
        namespace: str,
        top_k: int = 4,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[dict[str, object]]:
        """Return deterministic fake matches.

        Args:
            query: Query passed by the retriever.
            namespace: Namespace passed by the retriever.
            top_k: Number of requested results.
            metadata_filter: Optional metadata filter.

        Returns:
            list[dict[str, object]]: Fake vector-store matches.
        """

        assert query == "What is RAG?"
        assert namespace == "demo"
        assert top_k == 1
        assert metadata_filter == {"doc_id": {"$eq": "intro-1"}}

        return [
            {
                "id": "intro-1-chunk-0",
                "score": 0.91,
                "metadata": {
                    "text": "RAG combines retrieval with generation.",
                    "source": "intro.pdf",
                    "page": "2",
                    "doc_id": "intro-1",
                    "chunk_id": "intro-1-chunk-0",
                    "chunk_index": 0,
                },
            }
        ]


def test_retrieve_maps_vector_matches_to_chunks() -> None:
    """Retrieval maps raw vector-store matches into citation-ready chunks."""

    chunks = retrieve(
        "What is RAG?",
        user_id="demo",
        k=1,
        vectorstore=FakeVectorStore(),
        metadata_filter={"doc_id": {"$eq": "intro-1"}},
    )

    assert chunks == [
        RetrievedChunk(
            text="RAG combines retrieval with generation.",
            score=0.91,
            source="intro.pdf",
            page="2",
            doc_id="intro-1",
            chunk_id="intro-1-chunk-0",
            chunk_index=0,
        )
    ]
    assert chunks[0].citation() == "[source: intro.pdf, page 2]"
