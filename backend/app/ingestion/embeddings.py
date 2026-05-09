"""Embedding model factory for ingestion and retrieval."""

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


def get_embeddings() -> Embeddings:
    """Build the configured embedding model.

    Raises:
        ValueError: If the configured embedding provider is unsupported.

    Returns:
        Embeddings: A LangChain-compatible embedding model.
    """

    settings = get_settings()
    provider = settings.embedding_provider.lower()

    if provider == "openai":
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=settings.openai_api_key,
        )

    if provider in {"huggingface", "hf", "sentence-transformers"}:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
