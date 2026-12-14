"""Compact DuckDuckGo search tool for CrewAI."""
import time
from collections.abc import Iterable
from typing import Any, Type

from crewai.tools import BaseTool
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from pydantic import BaseModel, Field


MAX_RESULTS = 3
FETCH_LIMIT = 8
REQUEST_TIMEOUT = 12
SNIPPET_MAX_CHARS = 280
RETRY_DELAY_SECONDS = 0.3


def _is_valid_public_url(url: Any) -> bool:
    """Return True only for direct http(s) URLs (skip relative paths and ad redirects)."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned.startswith(("http://", "https://")):
        return False
    if "bing.com/aclick" in cleaned:
        return False
    return True


def _clean_text(value: Any, max_chars: int | None = None) -> str:
    """Normalize whitespace and optionally truncate text."""
    text = " ".join(str(value or "").split())
    if max_chars is not None and len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def _extract_valid_results(
    raw_results: Any, limit: int = MAX_RESULTS
) -> list[dict[str, str]]:
    """Filter, deduplicate, and normalize raw DDGS result dicts."""
    if not isinstance(raw_results, Iterable) or isinstance(
        raw_results, (str, bytes, dict)
    ):
        return []

    cleaned: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for item in raw_results:
        if not isinstance(item, dict):
            continue

        url = (item.get("href") or item.get("url") or "").strip()
        if not _is_valid_public_url(url) or url in seen_urls:
            continue

        title = _clean_text(item.get("title") or "Untitled")
        snippet = _clean_text(
            item.get("body") or item.get("snippet") or "",
            max_chars=SNIPPET_MAX_CHARS,
        )
        if not title and not snippet:
            continue

        seen_urls.add(url)
        cleaned.append({"title": title, "url": url, "snippet": snippet})
        if len(cleaned) >= limit:
            break

    return cleaned


def _format_results(results: list[dict[str, str]]) -> str:
    """Format validated search results concisely for the Research Analyst."""
    formatted = []
    for index, item in enumerate(results, start=1):
        formatted.append(
            f"{index}. {item['title']}\n"
            f"URL: {item['url']}\n"
            f"Snippet: {item['snippet']}"
        )
    return "\n\n".join(formatted)


class SearchInput(BaseModel):
    query: str = Field(..., description="A focused web search query.")


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Web Search"
    description: str = (
        "Search the public web for current information. "
        "Returns up to three concise results with real titles, URLs, and snippets."
    )
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        cleaned_query = _clean_text(query)
        if not cleaned_query:
            return "No search query provided. Do not invent sources or URLs."

        try:
            client = DDGS(timeout=REQUEST_TIMEOUT)
        except Exception as exc:
            return (
                f"Search unavailable: {type(exc).__name__}: {exc}. "
                "Do not invent sources or claim a web search succeeded."
            )

        attempts = (
            lambda: client.text(cleaned_query, max_results=FETCH_LIMIT),
            lambda: client.text(
                cleaned_query,
                max_results=FETCH_LIMIT,
                backend="yahoo,wikipedia,duckduckgo",
            ),
            lambda: client.news(cleaned_query, max_results=FETCH_LIMIT),
        )

        last_error: Exception | None = None
        for idx, search_fn in enumerate(attempts):
            try:
                raw_results = search_fn()
            except (DDGSException, Exception) as exc:
                last_error = exc
                if idx < len(attempts) - 1:
                    time.sleep(RETRY_DELAY_SECONDS)
                continue

            valid_results = _extract_valid_results(raw_results, limit=MAX_RESULTS)
            if valid_results:
                return _format_results(valid_results)

        if last_error is not None and "no results found" not in str(last_error).lower():
            return (
                f"Search unavailable: {type(last_error).__name__}: {last_error}. "
                "Do not invent sources or claim a web search succeeded."
            )

        return "No search results found. Do not invent sources or URLs."
