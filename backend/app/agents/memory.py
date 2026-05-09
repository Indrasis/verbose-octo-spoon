"""Conversation memory management."""

from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.config import get_settings


@dataclass
class ConversationState:
    """In-memory state for one conversation.

    Attributes:
        messages: Recent verbatim conversation messages.
        summary: Running summary of older conversation turns.
    """

    messages: list[BaseMessage] = field(default_factory=list)
    summary: str = ""


_CONVERSATIONS: dict[str, ConversationState] = {}


def get_conversation_state(conversation_id: str) -> ConversationState:
    """Return the state for a conversation, creating it when missing.

    Args:
        conversation_id: Stable conversation identifier.

    Returns:
        ConversationState: In-memory conversation state.
    """

    return _CONVERSATIONS.setdefault(conversation_id, ConversationState())


def get_memory_messages(conversation_id: str) -> list[BaseMessage]:
    """Build memory messages for a model call.

    Args:
        conversation_id: Stable conversation identifier.

    Returns:
        list[BaseMessage]: Summary message plus recent verbatim messages.
    """

    state = get_conversation_state(conversation_id)
    messages: list[BaseMessage] = []
    if state.summary:
        messages.append(
            SystemMessage(content=f"Conversation summary so far: {state.summary}")
        )
    messages.extend(state.messages)
    return messages


async def append_turn(
    conversation_id: str,
    user_message: str,
    assistant_message: str,
    summarizer: BaseChatModel,
) -> None:
    """Append one turn and summarize older messages if needed.

    Args:
        conversation_id: Stable conversation identifier.
        user_message: User message text.
        assistant_message: Assistant answer text.
        summarizer: Chat model used to update the running summary.
    """

    settings = get_settings()
    state = get_conversation_state(conversation_id)
    state.messages.extend(
        [HumanMessage(content=user_message), AIMessage(content=assistant_message)]
    )

    overflow = len(state.messages) - settings.max_history_messages
    if overflow <= 0:
        return

    overflow += overflow % 2
    messages_to_summarize = state.messages[:overflow]
    state.messages = state.messages[overflow:]
    state.summary = await _summarize_messages(
        existing_summary=state.summary,
        messages=messages_to_summarize,
        summarizer=summarizer,
    )


async def _summarize_messages(
    existing_summary: str,
    messages: list[BaseMessage],
    summarizer: BaseChatModel,
) -> str:
    """Update the running summary with older messages.

    Args:
        existing_summary: Existing summary text, if any.
        messages: Messages to fold into the summary.
        summarizer: Chat model used to generate the updated summary.

    Returns:
        str: Updated conversation summary.
    """

    transcript = "\n".join(
        f"{message.type}: {str(message.content)}" for message in messages
    )
    prompt = (
        "Update the conversation summary for a RAG assistant. Preserve user intent, "
        "assistant commitments, and unresolved follow-up context. Keep it concise.\n\n"
        f"Existing summary:\n{existing_summary or 'None'}\n\n"
        f"New messages:\n{transcript}"
    )
    response = await summarizer.ainvoke([HumanMessage(content=prompt)])
    return str(response.content)


def serialize_conversation(conversation_id: str) -> dict[str, object]:
    """Serialize a conversation for API responses.

    Args:
        conversation_id: Stable conversation identifier.

    Returns:
        dict[str, object]: Conversation summary and recent messages.
    """

    state = get_conversation_state(conversation_id)
    return {
        "conversation_id": conversation_id,
        "summary": state.summary,
        "messages": [
            {"role": message.type, "content": str(message.content)}
            for message in state.messages
        ],
    }


def clear_conversation(conversation_id: str) -> bool:
    """Delete a conversation from memory.

    Args:
        conversation_id: Stable conversation identifier.

    Returns:
        bool: Whether a conversation existed before deletion.
    """

    return _CONVERSATIONS.pop(conversation_id, None) is not None
