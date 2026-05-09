"""Document retrieval logic."""

import argparse
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import get_settings
from app.retrieval.vectorstore import PineconeVectorStore
from app.utils.logger import configure_logging


class VectorStoreQuery(Protocol):
    """Protocol for vector stores that can serve retrieval queries."""

    def query(
        self,
        query: str,
        namespace: str,
        top_k: int = 4,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[dict[str, object]]:
        """Query for matching chunks.

        Args:
            query: Natural-language search query.
            namespace: User namespace.
            top_k: Number of matches to return.
            metadata_filter: Optional metadata filter.

        Returns:
            list[dict[str, object]]: Raw vector-store matches.
        """


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk with citation metadata.

    Attributes:
        text: Retrieved chunk text.
        score: Similarity or reranking score.
        source: Original source filename.
        page: Source page or logical page reference.
        doc_id: Ingestion-time document identifier.
        chunk_id: Chunk identifier stored in the vector database.
        chunk_index: Chunk order within the document.
    """

    text: str
    score: float
    source: str
    page: str
    doc_id: str
    chunk_id: str
    chunk_index: int | None = None

    def citation(self) -> str:
        """Build a human-readable citation label.

        Returns:
            str: Citation label suitable for RAG answers.
        """

        return f"[source: {self.source}, page {self.page}]"


def _metadata_to_chunk(match: dict[str, Any]) -> RetrievedChunk:
    """Convert a raw vector-store match into a retrieved chunk.

    Args:
        match: Raw match dictionary from the vector store.

    Returns:
        RetrievedChunk: Normalized retrieval result.
    """

    metadata = match.get("metadata") or {}
    chunk_index = metadata.get("chunk_index")
    if chunk_index is not None:
        chunk_index = int(chunk_index)

    return RetrievedChunk(
        text=str(metadata.get("text", "")),
        score=float(match.get("score", 0.0)),
        source=str(metadata.get("source", "unknown")),
        page=str(metadata.get("page", "unknown")),
        doc_id=str(metadata.get("doc_id", "")),
        chunk_id=str(metadata.get("chunk_id", match.get("id", ""))),
        chunk_index=chunk_index,
    )


def _rerank(query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Optionally rerank chunks with a Hugging Face cross-encoder.

    Args:
        query: User query.
        chunks: Initial vector-search results.

    Returns:
        list[RetrievedChunk]: Reranked chunks if enabled, otherwise original chunks.
    """

    settings = get_settings()
    if not settings.enable_reranking or not chunks:
        return chunks

    from sentence_transformers import CrossEncoder

    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [(query, chunk.text) for chunk in chunks]
    scores = cross_encoder.predict(pairs)
    reranked = [
        RetrievedChunk(
            text=chunk.text,
            score=float(score),
            source=chunk.source,
            page=chunk.page,
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
        )
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    return sorted(reranked, key=lambda chunk: chunk.score, reverse=True)


def retrieve(
    query: str,
    user_id: str,
    k: int = 4,
    vectorstore: VectorStoreQuery | None = None,
    metadata_filter: dict[str, object] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks for a user query.

    Args:
        query: Natural-language search query.
        user_id: User namespace used to isolate data.
        k: Number of chunks to return.
        vectorstore: Optional vector store override for tests.
        metadata_filter: Optional vector-store metadata filter.

    Returns:
        list[RetrievedChunk]: Top-k chunks with citation metadata and scores.
    """

    store = vectorstore or PineconeVectorStore()
    matches = store.query(
        query=query,
        namespace=user_id,
        top_k=k,
        metadata_filter=metadata_filter,
    )
    chunks = [_metadata_to_chunk(match) for match in matches]
    return _rerank(query, chunks)[:k]


def build_parser() -> argparse.ArgumentParser:
    """Create the retrieval CLI argument parser.

    Returns:
        argparse.ArgumentParser: Parser for retrieval CLI arguments.
    """

    parser = argparse.ArgumentParser(description="Query AskMyDocs retrieval.")
    parser.add_argument("query", help="Query to search for.")
    parser.add_argument("--user", required=True, help="User id / Pinecone namespace.")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to return.")
    return parser


def main() -> None:
    """Run the retrieval CLI."""

    configure_logging()
    parser = build_parser()
    args = parser.parse_args()
    chunks = retrieve(args.query, user_id=args.user, k=args.k)

    for index, chunk in enumerate(chunks, start=1):
        print(f"{index}. score={chunk.score:.4f} {chunk.citation()}")
        print(chunk.text[:500].strip())
        print()


if __name__ == "__main__":
    main()
