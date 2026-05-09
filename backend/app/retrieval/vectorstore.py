"""Pinecone vector store integration."""

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pinecone import Pinecone

from app.config import get_settings
from app.ingestion.embeddings import get_embeddings


class PineconeVectorStore:
    """Thin Pinecone wrapper for document chunks."""

    def __init__(self, embeddings: Embeddings | None = None) -> None:
        """Initialize the Pinecone index client.

        Args:
            embeddings: Optional embedding model override.

        Raises:
            ValueError: If Pinecone configuration is missing.
        """

        settings = get_settings()
        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is required for Pinecone operations.")

        self._embeddings = embeddings or get_embeddings()
        self._client = Pinecone(api_key=settings.pinecone_api_key)
        self._index_name = settings.pinecone_index_name
        self._index = self._client.Index(self._index_name)

    def upsert(self, documents: Sequence[Document], namespace: str) -> int:
        """Embed and upsert documents into a Pinecone namespace.

        Args:
            documents: Chunked documents to store.
            namespace: Pinecone namespace, usually the user id.

        Returns:
            int: Number of vectors upserted.
        """

        if not documents:
            return 0

        texts = [document.page_content for document in documents]
        vectors = self._embeddings.embed_documents(texts)
        records = []

        for document, vector in zip(documents, vectors, strict=True):
            chunk_id = str(document.metadata["chunk_id"])
            metadata = {
                **document.metadata,
                "text": document.page_content,
            }
            records.append(
                {
                    "id": chunk_id,
                    "values": vector,
                    "metadata": metadata,
                }
            )

        self._index.upsert(vectors=records, namespace=namespace)
        return len(records)

    def query(
        self,
        query: str,
        namespace: str,
        top_k: int = 4,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[dict[str, object]]:
        """Query Pinecone for similar document chunks.

        Args:
            query: Natural-language query.
            namespace: Pinecone namespace to search.
            top_k: Number of matches to return.
            metadata_filter: Optional Pinecone metadata filter.

        Returns:
            list[dict[str, object]]: Raw match dictionaries including metadata.
        """

        vector = self._embeddings.embed_query(query)
        response = self._index.query(
            vector=vector,
            namespace=namespace,
            top_k=top_k,
            include_metadata=True,
            filter=metadata_filter,
        )
        return [match.to_dict() for match in response.matches]

    def delete_namespace(self, namespace: str) -> None:
        """Delete all vectors in a namespace.

        Args:
            namespace: Pinecone namespace to clear.
        """

        self._index.delete(delete_all=True, namespace=namespace)

    def delete_document(self, namespace: str, doc_id: str) -> None:
        """Delete vectors for one document in a namespace.

        Args:
            namespace: Pinecone namespace containing the document.
            doc_id: Document identifier to delete.
        """

        self._index.delete(
            namespace=namespace,
            filter={"doc_id": {"$eq": doc_id}},
        )
