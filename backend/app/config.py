"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the AskMyDocs backend.

    Attributes:
        openai_api_key: API key used for OpenAI LLM and embedding calls.
        pinecone_api_key: API key used to connect to Pinecone.
        tavily_api_key: Optional API key used for Tavily web search.
        pinecone_index_name: Pinecone index name for vector storage.
        pinecone_env: Pinecone environment or cloud/region descriptor.
        llm_provider: Configured LLM provider.
        llm_model: Configured chat model name.
        embedding_provider: Configured embedding provider.
        log_level: Logging verbosity.
        chunk_size: Target chunk size for document splitting.
        chunk_overlap: Overlap between adjacent chunks.
        max_upload_size_mb: Maximum accepted upload size in megabytes.
        enable_reranking: Whether to rerank retrieved chunks with a cross-encoder.
        max_history_messages: Maximum recent messages kept verbatim per conversation.
        min_retrieval_score: Minimum similarity score considered relevant.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    pinecone_index_name: str = Field(default="askmydocs", alias="PINECONE_INDEX_NAME")
    pinecone_env: str = Field(default="", alias="PINECONE_ENV")
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    embedding_provider: str = Field(default="openai", alias="EMBEDDING_PROVIDER")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")
    max_upload_size_mb: int = Field(default=20, alias="MAX_UPLOAD_SIZE_MB")
    enable_reranking: bool = Field(default=False, alias="ENABLE_RERANKING")
    max_history_messages: int = Field(default=12, alias="MAX_HISTORY_MESSAGES")
    min_retrieval_score: float = Field(default=0.15, alias="MIN_RETRIEVAL_SCORE")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings.

    Returns:
        Settings: Environment-backed settings for the running process.
    """

    return Settings()
