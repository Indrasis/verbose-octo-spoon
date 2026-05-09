"""LLM factory for chat and agent workflows."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import get_settings


def get_chat_model(streaming: bool = True) -> BaseChatModel:
    """Build the configured chat model.

    Args:
        streaming: Whether the model should stream tokens.

    Raises:
        ValueError: If the configured LLM provider is unsupported.

    Returns:
        BaseChatModel: LangChain-compatible chat model.
    """

    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "openai":
        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.2,
            streaming=streaming,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
