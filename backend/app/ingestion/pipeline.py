"""Document ingestion pipeline CLI and orchestration."""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.chunker import chunk_documents
from app.ingestion.loaders import load_document
from app.retrieval.vectorstore import PineconeVectorStore
from app.utils.logger import configure_logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Result of a document ingestion run.

    Attributes:
        doc_id: Document identifier stored in chunk metadata.
        source: Original source filename.
        chunk_count: Number of chunks upserted.
    """

    doc_id: str
    source: str
    chunk_count: int


def ingest_file(
    file_path: str | Path,
    user_id: str,
    source_name: str | None = None,
) -> IngestionResult:
    """Load, chunk, embed, and store a document in the user's namespace.

    Args:
        file_path: Path to the document to ingest.
        user_id: User namespace used to isolate vectors in Pinecone.
        source_name: Optional original filename for source metadata.

    Raises:
        FileNotFoundError: If the file does not exist.

    Returns:
        IngestionResult: Document id, source, and number of chunks ingested.
    """

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    documents = load_document(path, source_name=source_name)
    chunks = chunk_documents(documents)
    vectorstore = PineconeVectorStore()
    inserted_count = vectorstore.upsert(chunks, namespace=user_id)
    doc_id = str(chunks[0].metadata["doc_id"]) if chunks else ""
    source = str(chunks[0].metadata["source"]) if chunks else source_name or path.name
    logger.info("Ingested %s chunks from %s for user %s", inserted_count, path, user_id)
    return IngestionResult(
        doc_id=doc_id,
        source=source,
        chunk_count=inserted_count,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser.

    Returns:
        argparse.ArgumentParser: Parser for ingestion CLI arguments.
    """

    parser = argparse.ArgumentParser(description="Ingest a document into AskMyDocs.")
    parser.add_argument("file_path", help="Path to the document to ingest.")
    parser.add_argument("--user", required=True, help="User id / Pinecone namespace.")
    return parser


def main() -> None:
    """Run the ingestion CLI."""

    configure_logging()
    parser = build_parser()
    args = parser.parse_args()
    result = ingest_file(args.file_path, user_id=args.user)
    print(f"Ingested {result.chunk_count} chunks")


if __name__ == "__main__":
    main()
