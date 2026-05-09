"""Chat routes for agentic RAG conversations."""

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agents.llms import get_chat_model
from app.agents.memory import (
    append_turn,
    clear_conversation,
    get_memory_messages,
    serialize_conversation,
)
from app.agents.rag_agent import stream_agent_response

router = APIRouter(tags=["chat"])
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """Request body for the chat endpoint.

    Attributes:
        user_id: User namespace for document retrieval.
        message: User's current message.
        conversation_id: Stable id for the conversation history.
        k: Number of retrieved chunks to include.
    """

    user_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=10)


class ConversationResponse(BaseModel):
    """Response body for conversation history.

    Attributes:
        conversation_id: Stable conversation identifier.
        summary: Running summary of older turns.
        messages: Recent verbatim messages.
    """

    conversation_id: str
    summary: str
    messages: list[dict[str, str]]


def _sse(event: str, data: dict[str, object]) -> str:
    """Serialize an SSE event.

    Args:
        event: Event name.
        data: JSON-serializable event payload.

    Returns:
        str: Server-Sent Events formatted string.
    """

    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_chat_response(request: ChatRequest) -> AsyncIterator[str]:
    """Stream the RAG response as Server-Sent Events.

    Args:
        request: Current chat request.

    Yields:
        str: SSE events containing status, citations, tokens, and completion.
    """

    try:
        history = get_memory_messages(request.conversation_id)
        response_parts: list[str] = []
        done_data: dict[str, object] = {"conversation_id": request.conversation_id}
        async for event in stream_agent_response(
            user_id=request.user_id,
            message=request.message,
            history=history,
            k=request.k,
        ):
            if event.type == "token":
                response_parts.append(str(event.data.get("text", "")))
            if event.type == "done":
                done_data = {**event.data, "conversation_id": request.conversation_id}
                continue
            yield _sse(event.type, event.data)

        answer = "".join(response_parts)
        summarizer = get_chat_model(streaming=False)
        await append_turn(
            conversation_id=request.conversation_id,
            user_message=request.message,
            assistant_message=answer,
            summarizer=summarizer,
        )
        yield _sse("done", done_data)
    except Exception:
        logger.exception("Chat stream failed for conversation %s", request.conversation_id)
        yield _sse(
            "error",
            {"message": "Chat failed. Check backend logs for details."},
        )


@router.post("/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    """Answer a user question with retrieved document context.

    Args:
        request: Chat request containing user id, message, and conversation id.

    Raises:
        HTTPException: If chat setup fails before streaming starts.

    Returns:
        StreamingResponse: SSE stream of answer tokens and metadata.
    """

    try:
        stream = _stream_chat_response(request)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start chat response.",
        ) from exc

    return StreamingResponse(stream, media_type="text/event-stream")


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> ConversationResponse:
    """Fetch conversation memory.

    Args:
        conversation_id: Stable conversation identifier.

    Returns:
        ConversationResponse: Summary and recent messages.
    """

    return ConversationResponse(**serialize_conversation(conversation_id))


@router.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str) -> dict[str, bool | str]:
    """Clear conversation memory.

    Args:
        conversation_id: Stable conversation identifier.

    Returns:
        dict[str, bool | str]: Deletion status.
    """

    deleted = clear_conversation(conversation_id)
    return {"conversation_id": conversation_id, "deleted": deleted}
