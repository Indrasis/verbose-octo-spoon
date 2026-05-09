"""Document chunking utilities."""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import get_settings


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split loaded documents into retrieval-sized chunks.

    Args:
        documents: Source documents to split.

    Returns:
        list[Document]: Chunked documents with inherited metadata plus chunk ids.
    """

    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = (
            f"{chunk.metadata.get('doc_id', 'doc')}-chunk-{index}"
        )

    return chunks
