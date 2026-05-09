"""Streamlit frontend entry point for AskMyDocs."""

from collections.abc import Iterator
from dataclasses import dataclass
import json
import os
from uuid import uuid4

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BACKEND_URL = "http://localhost:8000"
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]


@dataclass(frozen=True)
class StreamEvent:
    """Server-Sent Event parsed from the backend stream.

    Attributes:
        event: Event name.
        data: Event payload.
    """

    event: str
    data: dict[str, object]


def init_state() -> None:
    """Initialize Streamlit session state."""

    st.session_state.setdefault(
        "backend_url",
        os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL),
    )
    st.session_state.setdefault("user_id", "demo")
    st.session_state.setdefault("conversation_id", f"chat-{uuid4().hex[:8]}")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("documents", [])


def backend_url() -> str:
    """Return the normalized backend base URL.

    Returns:
        str: Backend URL without a trailing slash.
    """

    return str(st.session_state.backend_url).rstrip("/")


def upload_document(uploaded_file: object, user_id: str) -> dict[str, object]:
    """Upload a document to the backend.

    Args:
        uploaded_file: Streamlit uploaded file object.
        user_id: User namespace for ingestion.

    Raises:
        requests.HTTPError: If the backend rejects the upload.

    Returns:
        dict[str, object]: Backend upload response.
    """

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    response = requests.post(
        f"{backend_url()}/documents/upload",
        data={"user_id": user_id},
        files=files,
        timeout=120,
    )
    response.raise_for_status()
    return dict(response.json())


def delete_document(doc_id: str, user_id: str) -> None:
    """Delete a document from the backend.

    Args:
        doc_id: Document identifier.
        user_id: User namespace.
    """

    response = requests.delete(
        f"{backend_url()}/documents/{doc_id}",
        params={"user_id": user_id},
        timeout=30,
    )
    response.raise_for_status()


def clear_conversation(conversation_id: str) -> None:
    """Clear conversation memory in the backend.

    Args:
        conversation_id: Conversation identifier.
    """

    requests.delete(
        f"{backend_url()}/conversations/{conversation_id}",
        timeout=30,
    )


def parse_sse(lines: Iterator[str]) -> Iterator[StreamEvent]:
    """Parse backend Server-Sent Events.

    Args:
        lines: Response line iterator.

    Yields:
        StreamEvent: Parsed event payloads.
    """

    event_name = "message"
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                yield StreamEvent(event=event_name, data=json.loads(payload))
            event_name = "message"
            data_lines = []
            continue

        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())


def stream_chat(message: str) -> Iterator[StreamEvent]:
    """Open a streaming chat request.

    Args:
        message: User message.

    Raises:
        requests.HTTPError: If the backend rejects the request.

    Yields:
        StreamEvent: Parsed stream events.
    """

    response = requests.post(
        f"{backend_url()}/chat",
        json={
            "user_id": st.session_state.user_id,
            "conversation_id": st.session_state.conversation_id,
            "message": message,
            "k": 4,
        },
        stream=True,
        timeout=180,
    )
    response.raise_for_status()
    yield from parse_sse(response.iter_lines(decode_unicode=True))


def render_sidebar() -> None:
    """Render settings, upload controls, and document management."""

    with st.sidebar:
        st.text_input("Backend URL", key="backend_url")
        st.text_input("User ID", key="user_id")

        uploaded_files = st.file_uploader(
            "Upload documents",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Upload", use_container_width=True):
            progress = st.progress(0)
            for index, uploaded_file in enumerate(uploaded_files, start=1):
                try:
                    with st.spinner(f"Uploading {uploaded_file.name}"):
                        result = upload_document(
                            uploaded_file,
                            st.session_state.user_id,
                        )
                    st.session_state.documents.append(result)
                    progress.progress(index / len(uploaded_files))
                except requests.RequestException as exc:
                    st.error(f"Upload failed: {exc}")
                    break
            else:
                st.success("Upload complete")

        st.divider()
        st.caption("Documents")
        if not st.session_state.documents:
            st.write("No documents uploaded in this session.")

        for document in list(st.session_state.documents):
            filename = str(document.get("filename", "document"))
            doc_id = str(document.get("doc_id", ""))
            chunks = document.get("chunks_ingested", 0)
            cols = st.columns([0.72, 0.28])
            cols[0].markdown(f"**{filename}**  \n`{chunks}` chunks")
            if cols[1].button(
                "Delete",
                key=f"delete-{doc_id}",
                use_container_width=True,
            ):
                try:
                    delete_document(doc_id, st.session_state.user_id)
                except requests.RequestException as exc:
                    st.error(f"Delete failed: {exc}")
                    continue
                st.session_state.documents = [
                    item
                    for item in st.session_state.documents
                    if item.get("doc_id") != doc_id
                ]
                st.rerun()

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            clear_conversation(st.session_state.conversation_id)
            st.session_state.messages = []
            st.session_state.conversation_id = f"chat-{uuid4().hex[:8]}"
            st.rerun()


def render_message_history() -> None:
    """Render prior chat messages."""

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("tools"):
                with st.expander("Tools used"):
                    for tool in message["tools"]:
                        st.code(json.dumps(tool, indent=2), language="json")
            if message.get("citations"):
                with st.expander("Citations"):
                    for citation in message["citations"]:
                        st.markdown(
                            f"`{citation.get('source')}` page `{citation.get('page')}` "
                            f"score `{float(citation.get('score', 0.0)):.3f}`"
                        )
                        if citation.get("text"):
                            st.caption(str(citation["text"]))


def handle_chat(prompt: str) -> None:
    """Send a user prompt and render the streamed assistant response.

    Args:
        prompt: User prompt.
    """

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.empty()
        tools: list[dict[str, object]] = []
        citations: list[dict[str, object]] = []

        def token_stream() -> Iterator[str]:
            """Yield assistant tokens while collecting stream metadata.

            Yields:
                str: Assistant answer tokens.
            """

            for event in stream_chat(prompt):
                if event.event == "status":
                    status_box.caption(str(event.data.get("message", "")))
                elif event.event == "tool":
                    tools.append(event.data)
                    status_box.caption(f"Tool: {event.data.get('name')}")
                elif event.event == "citations":
                    citations = list(event.data.get("citations", []))
                elif event.event == "token":
                    yield str(event.data.get("text", ""))
                elif event.event == "error":
                    st.error(str(event.data.get("message", "Chat failed.")))
                    return

        try:
            answer = str(st.write_stream(token_stream()))
        except requests.RequestException as exc:
            st.error(f"Backend request failed: {exc}")
            return

        status_box.empty()
        if tools:
            with st.expander("Tools used"):
                for tool in tools:
                    st.code(json.dumps(tool, indent=2), language="json")
        if citations:
            with st.expander("Citations"):
                for citation in citations:
                    st.markdown(
                        f"`{citation.get('source')}` page `{citation.get('page')}` "
                        f"score `{float(citation.get('score', 0.0)):.3f}`"
                    )
                    if citation.get("text"):
                        st.caption(str(citation["text"]))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "tools": tools,
            "citations": citations,
        }
    )


def main() -> None:
    """Render the AskMyDocs Streamlit app."""

    st.set_page_config(
        page_title="AskMyDocs",
        page_icon=":material/description:",
        layout="wide",
    )
    init_state()

    st.title("AskMyDocs")

    render_sidebar()
    render_message_history()

    prompt = st.chat_input("Ask about your documents")
    if prompt:
        handle_chat(prompt)


if __name__ == "__main__":
    main()
