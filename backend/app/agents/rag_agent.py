"""RAG agent orchestration."""

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.agents.llms import get_chat_model
from app.agents.tools import calculator, search_documents, summarize_document, web_search
from app.config import get_settings
from app.retrieval.retriever import RetrievedChunk

AgentEventType = Literal["status", "tool", "citations", "token", "done"]

AGENT_SYSTEM_PROMPT = """You are AskMyDocs, a document-grounded assistant with tools.
Prefer uploaded documents first. Use web information only when document search has no relevant answer or the user asks for current/latest/news information that is not in the documents.
If answering from uploaded documents, cite sources inline as [source: filename, page X].
If context is insufficient, say "I don't know based on your documents" unless web search was used.
Keep answers concise and faithful to the tool context."""


@dataclass(frozen=True)
class AgentEvent:
    """A stream event emitted by the RAG agent.

    Attributes:
        type: Event type for the API stream.
        data: Event payload.
    """

    type: AgentEventType
    data: dict[str, object]


def _format_document_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks for the answer prompt.

    Args:
        chunks: Retrieved document chunks.

    Returns:
        str: Prompt-ready context block.
    """

    if not chunks:
        return "No relevant document context was found."

    return "\n\n".join(
        f"{chunk.citation()}\nChunk ID: {chunk.chunk_id}\n{chunk.text}"
        for chunk in chunks
    )


def _extract_calculation(message: str) -> str | None:
    """Extract a simple arithmetic expression from a message.

    Args:
        message: User message.

    Returns:
        str | None: Arithmetic expression if one is present.
    """

    explicit_calculation = re.search(r"\b(calculate|calculator|compute)\b", message, re.I)
    casual_question = re.search(r"\bwhat is\b", message, re.I)
    if not explicit_calculation and not casual_question:
        return None

    matches = re.findall(r"[\d][\d\s+\-*/().,%]*[\d%)]", message)
    if not matches:
        return None

    expression = max(matches, key=len).strip()
    has_operator = bool(re.search(r"[+\-*/%]", expression))
    if explicit_calculation or has_operator:
        return expression
    return None


def _extract_doc_id_for_summary(message: str) -> str | None:
    """Extract a document id from a summary request.

    Args:
        message: User message.

    Returns:
        str | None: Document id if the message asks for one.
    """

    if not re.search(r"\b(summarize|summary)\b", message, re.I):
        return None

    match = re.search(
        r"\bdoc(?:ument)?(?:\s+id)?\s*[:#-]?\s*([A-Za-z0-9_.-]+)",
        message,
        re.I,
    )
    return match.group(1) if match else None


def _needs_fresh_web_context(message: str) -> bool:
    """Return whether a question likely needs current web context.

    Args:
        message: User message.

    Returns:
        bool: Whether the query should fall back to web search when docs are weak.
    """

    return bool(
        re.search(
            r"\b(latest|current|today|news|recent|2026|now|web|internet)\b",
            message,
            re.I,
        )
    )


def _is_relevant(chunks: list[RetrievedChunk]) -> bool:
    """Check whether retrieved chunks meet the relevance threshold.

    Args:
        chunks: Retrieved document chunks.

    Returns:
        bool: Whether at least one chunk appears relevant.
    """

    settings = get_settings()
    return (
        bool(chunks)
        and max(chunk.score for chunk in chunks) >= settings.min_retrieval_score
    )


async def stream_agent_response(
    user_id: str,
    message: str,
    history: list[BaseMessage],
    k: int = 4,
) -> AsyncIterator[AgentEvent]:
    """Run the RAG agent and stream answer events.

    Args:
        user_id: User namespace for tools.
        message: User message.
        history: Conversation memory messages.
        k: Number of document chunks to retrieve.

    Yields:
        AgentEvent: Tool traces, citations, tokens, and completion event.
    """

    model = get_chat_model(streaming=True)
    non_streaming_model = get_chat_model(streaming=False)
    tool_context = ""
    chunks: list[RetrievedChunk] = []

    expression = _extract_calculation(message)
    doc_id = _extract_doc_id_for_summary(message)

    if expression:
        yield AgentEvent("tool", {"name": "calculator", "input": expression})
        result = calculator(expression)
        tool_context = f"Calculator result for {expression}: {result}"
    elif doc_id:
        yield AgentEvent("tool", {"name": "summarize_document", "input": doc_id})
        tool_context = await summarize_document(
            doc_id=doc_id,
            user_id=user_id,
            summarizer=non_streaming_model,
        )
    else:
        yield AgentEvent("status", {"message": "Searching documents"})
        yield AgentEvent("tool", {"name": "search_documents", "input": message})
        chunks = search_documents(message, user_id=user_id, k=k)
        citations = [
            {
                "source": chunk.source,
                "page": chunk.page,
                "chunk_id": chunk.chunk_id,
                "score": chunk.score,
                "text": chunk.text,
            }
            for chunk in chunks
        ]
        yield AgentEvent("citations", {"citations": citations})

        if _is_relevant(chunks):
            tool_context = _format_document_context(chunks)
        elif _needs_fresh_web_context(message):
            yield AgentEvent("tool", {"name": "web_search", "input": message})
            tool_context = web_search(message)
        else:
            tool_context = "No relevant document context was found."

    prompt = f"Tool context:\n{tool_context}\n\nUser question:\n{message}"
    messages: list[BaseMessage] = [
        SystemMessage(content=AGENT_SYSTEM_PROMPT),
        *history,
        HumanMessage(content=prompt),
    ]

    yield AgentEvent("status", {"message": "Generating answer"})
    async for chunk in model.astream(messages):
        token = str(chunk.content or "")
        if token:
            yield AgentEvent("token", {"text": token})

    yield AgentEvent("done", {"message": "complete"})
