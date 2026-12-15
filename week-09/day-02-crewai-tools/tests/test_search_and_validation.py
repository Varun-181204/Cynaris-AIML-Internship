from unittest.mock import patch

from main import build_validation_section, validate_citations
from search_tools import (
    DuckDuckGoSearchTool,
    get_search_count,
    get_search_results,
    get_search_urls,
    reset_search_urls,
)


def setup_function():
    reset_search_urls()


def test_blocks_third_search_and_resets_counter():
    tool = DuckDuckGoSearchTool()
    sample = [
        {
            "title": "Valid Source",
            "body": "Verified snippet.",
            "href": "https://example.org/article",
        }
    ]

    with patch("search_tools.DDGS") as mock_ddgs:
        mock_ddgs.return_value.text.return_value = sample

        first = tool._run("first query")
        second = tool._run("second query")
        third = tool._run("third query")

    assert "https://example.org/article" in first
    assert "https://example.org/article" in second
    assert "rejected" in third.lower()
    assert "maximum of 2" in third.lower()
    assert get_search_count() == 2
    assert mock_ddgs.return_value.text.call_count == 2

    reset_search_urls()
    assert get_search_count() == 0
    assert get_search_urls() == set()
    assert get_search_results() == []

    with patch("search_tools.DDGS") as mock_ddgs:
        mock_ddgs.return_value.text.return_value = sample
        after_reset = tool._run("fresh workflow query")

    assert "https://example.org/article" in after_reset
    assert get_search_count() == 1


def test_rejects_invalid_redirect_and_tracking_urls_and_keeps_valid_urls():
    tool = DuckDuckGoSearchTool()
    rows = [
        {"title": "Relative", "body": "bad", "href": "/go/v1/redirect"},
        {"title": "DuckDuckGo Go", "body": "bad", "href": "https://duckduckgo.com/go/abc"},
        {"title": "DDG Redirect", "body": "bad", "href": "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com"},
        {"title": "Bing Host", "body": "bad", "href": "https://www.bing.com/search?q=ai"},
        {"title": "Ad Click", "body": "bad", "href": "https://example.com/aclick?id=1"},
        {"title": "No Scheme", "body": "bad", "href": "ftp://example.org/file"},
        {"title": "Valid Article", "body": "good snippet", "href": "https://nih.gov/ai-health"},
    ]

    with patch("search_tools.DDGS") as mock_ddgs:
        mock_ddgs.return_value.text.return_value = rows
        output = tool._run("ai healthcare")

    assert "https://nih.gov/ai-health" in output
    assert "/go/" not in output
    assert "uddg" not in output
    assert "bing.com" not in output
    assert "/aclick" not in output
    assert "ftp://" not in output
    assert get_search_urls() == {"https://nih.gov/ai-health"}
    assert len(get_search_results()) == 1


def test_removes_unsupported_urls_and_reports_source_capture_status():
    searched = {"https://nih.gov/ai-health"}
    report = (
        "Valid claim (https://nih.gov/ai-health) and "
        "fabricated claim (https://fake.example.com/paper)."
    )

    clean_report, report_urls, unsupported = validate_citations(report, searched)

    assert "https://nih.gov/ai-health" in clean_report
    assert "https://fake.example.com/paper" not in clean_report
    assert "[REMOVED: unverified URL]" in clean_report
    assert report_urls == {
        "https://nih.gov/ai-health",
        "https://fake.example.com/paper",
    }
    assert unsupported == {"https://fake.example.com/paper"}

    validation = build_validation_section(
        report_urls=set(),
        searched_urls=searched,
        unsupported=set(),
        records=[{"title": "Valid", "url": "https://nih.gov/ai-health", "snippet": "..."}],
    )
    assert (
        "SOURCE CAPTURE PASSED: Search records were collected and appended "
        "separately. Factual claims still require human review."
    ) in validation
