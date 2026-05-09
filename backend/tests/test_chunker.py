"""Tests for document chunking."""

from langchain_core.documents import Document

from app.ingestion.chunker import chunk_documents


def test_chunk_documents_preserves_metadata() -> None:
    """Chunking preserves source metadata and adds chunk identifiers."""

    document = Document(
        page_content="This is a short document about retrieval augmented generation.",
        metadata={"source": "sample.txt", "page": "1", "doc_id": "sample-1"},
    )

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "sample.txt"
    assert chunks[0].metadata["page"] == "1"
    assert chunks[0].metadata["doc_id"] == "sample-1"
    assert chunks[0].metadata["chunk_id"] == "sample-1-chunk-0"
