"""Agent tool definitions."""

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

import numexpr
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from app.config import get_settings
from app.retrieval.retriever import RetrievedChunk, retrieve


@dataclass(frozen=True)
class ToolTrace:
    """Trace information for a tool call.

    Attributes:
        name: Tool name.
        input: Tool input.
        output_preview: Short preview of the tool output.
    """

    name: str
    input: str
    output_preview: str


def search_documents(query: str, user_id: str, k: int = 4) -> list[RetrievedChunk]:
    """Search the user's uploaded documents.

    Args:
        query: Natural-language search query.
        user_id: User namespace for retrieval.
        k: Number of chunks to return.

    Returns:
        list[RetrievedChunk]: Retrieved document chunks.
    """

    return retrieve(query=query, user_id=user_id, k=k)


def calculator(expression: str) -> str:
    """Evaluate a simple numeric expression.

    Args:
        expression: Arithmetic expression to evaluate.

    Raises:
        ValueError: If the expression contains unsupported characters.

    Returns:
        str: Computed result.
    """

    if not re.fullmatch(r"[\d\s+\-*/().,%]+", expression):
        raise ValueError("Calculator supports only numeric arithmetic expressions.")

    normalized = expression.replace("%", "/100")
    result = numexpr.evaluate(normalized).item()
    return str(result)


def web_search(query: str, max_results: int = 3) -> str:
    """Search the web using Tavily when configured, otherwise DuckDuckGo.

    Args:
        query: Web search query.
        max_results: Maximum results to return.

    Returns:
        str: Compact search result summary.
    """

    settings = get_settings()
    if settings.tavily_api_key:
        return _tavily_search(
            query=query,
            api_key=settings.tavily_api_key,
            max_results=max_results,
        )
    return _duckduckgo_search(query=query)


def _tavily_search(query: str, api_key: str, max_results: int) -> str:
    """Run a Tavily search request.

    Args:
        query: Web search query.
        api_key: Tavily API key.
        max_results: Maximum results to request.

    Returns:
        str: Compact result summary.
    """

    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        data = json.loads(response.read().decode("utf-8"))

    results = data.get("results", [])
    return "\n".join(
        f"- {item.get('title', 'Untitled')}: {item.get('content', '')} "
        f"({item.get('url', '')})"
        for item in results[:max_results]
    )


def _duckduckgo_search(query: str) -> str:
    """Run a zero-key DuckDuckGo instant-answer lookup.

    Args:
        query: Web search query.

    Returns:
        str: Compact result summary.
    """

    params = urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
    )
    url = f"https://api.duckduckgo.com/?{params}"
    with urllib.request.urlopen(url, timeout=15) as response:
        data: dict[str, Any] = json.loads(response.read().decode("utf-8"))

    answer = data.get("AbstractText") or data.get("Answer")
    if answer:
        source = data.get("AbstractURL") or "DuckDuckGo"
        return f"{answer}\nSource: {source}"

    topics = data.get("RelatedTopics", [])
    snippets = []
    for topic in topics:
        if isinstance(topic, dict) and topic.get("Text"):
            snippets.append(f"- {topic['Text']} ({topic.get('FirstURL', '')})")
        if len(snippets) >= 3:
            break
    return "\n".join(snippets) or "No web results found."


async def summarize_document(
    doc_id: str,
    user_id: str,
    summarizer: BaseChatModel,
    k: int = 20,
) -> str:
    """Summarize chunks from one document.

    Args:
        doc_id: Document identifier stored in chunk metadata.
        user_id: User namespace for retrieval.
        summarizer: Chat model used to produce the summary.
        k: Maximum chunks to retrieve for the summary.

    Returns:
        str: Document summary.
    """

    chunks = retrieve(
        query=f"Summarize document {doc_id}",
        user_id=user_id,
        k=k,
        metadata_filter={"doc_id": {"$eq": doc_id}},
    )
    if not chunks:
        return f"No chunks found for document id {doc_id}."

    context = "\n\n".join(f"{chunk.citation()}\n{chunk.text}" for chunk in chunks)
    prompt = (
        "Summarize the following document chunks. Include the most important "
        "points and cite sources inline.\n\n"
        f"{context}"
    )
    response = await summarizer.ainvoke([HumanMessage(content=prompt)])
    return str(response.content)
