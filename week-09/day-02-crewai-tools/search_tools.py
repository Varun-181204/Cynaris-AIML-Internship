from typing import Type
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from ddgs import DDGS

_MAX_SEARCHES_PER_RUN = 2
_SEARCH_RESULTS = {}
_SEARCH_CALL_COUNT = 0


def reset_search_urls():
    global _SEARCH_CALL_COUNT
    _SEARCH_RESULTS.clear()
    _SEARCH_CALL_COUNT = 0


def get_search_count():
    return _SEARCH_CALL_COUNT


def get_search_urls():
    return set(_SEARCH_RESULTS.keys())


def get_search_results():
    return list(_SEARCH_RESULTS.values())


class SearchInput(BaseModel):
    query: str = Field(..., description="Concise web search query")


class DuckDuckGoSearchTool(BaseTool):
    name: str = "duckduckgo_web_search"
    description: str = (
        "Search the public web. Return complete direct HTTP or HTTPS URLs. "
        "Never invent or repair a URL."
    )
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        global _SEARCH_CALL_COUNT
        if _SEARCH_CALL_COUNT >= _MAX_SEARCHES_PER_RUN:
            return (
                f"Search rejected: maximum of {_MAX_SEARCHES_PER_RUN} DuckDuckGo "
                "searches allowed per workflow run. Do not invent sources."
            )

        _SEARCH_CALL_COUNT += 1
        try:
            rows = list(DDGS().text(query, max_results=10))
            valid = []

            for row in rows:
                url = (row.get("href") or "").strip()
                parsed = urlparse(url)

                if (
    parsed.scheme not in ("http", "https")
    or not parsed.netloc
    or "/go/" in parsed.path.lower()
    or parsed.path.lower().startswith("/aclick")
    or (parsed.hostname or "").lower() in {"bing.com", "www.bing.com"}
    or "uddg" in parsed.query.lower()
):
                    continue

                record = {
                    "title": row.get("title", "Untitled"),
                    "snippet": row.get("body", ""),
                    "url": url,
                }
                _SEARCH_RESULTS[url] = record

                valid.append(
                    f"TITLE: {record['title']}\n"
                    f"SNIPPET: {record['snippet']}\n"
                    f"URL: {url}"
                )

                if len(valid) >= 5:
                    break

            if not valid:
                return "No valid direct URLs found. Do not invent sources."

            return "\n\n".join(valid)

        except Exception as exc:
            return f"Search unavailable: {type(exc).__name__}: {exc}"

