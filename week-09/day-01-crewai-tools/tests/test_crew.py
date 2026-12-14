from unittest.mock import MagicMock, patch

from crewai import Process
from ddgs.exceptions import DDGSException

from crew import DEFAULT_MODEL, build_crew
from search_tools import DuckDuckGoSearchTool


def test_crew_has_three_agents_and_three_tasks():
    crew = build_crew(use_web_search=False)
    assert len(crew.agents) == 3
    assert len(crew.tasks) == 3


def test_agents_have_expected_roles():
    crew = build_crew(use_web_search=False)
    assert [agent.role for agent in crew.agents] == [
        "Research Analyst",
        "Research Writer",
        "Quality Reviewer",
    ]


def test_crew_uses_sequential_process():
    crew = build_crew(use_web_search=False)
    assert crew.process == Process.sequential


def test_web_search_tool_configuration():
    tool = DuckDuckGoSearchTool()
    assert tool.name == "DuckDuckGo Web Search"
    assert "public web" in tool.description


def test_agent_configuration_for_web_and_no_web_modes():
    no_web_crew = build_crew(use_web_search=False)
    assert no_web_crew.agents[0].tools == []
    assert no_web_crew.agents[0].max_iter <= 4
    assert no_web_crew.agents[1].max_iter <= 3
    assert no_web_crew.agents[2].max_iter <= 3
    assert "ollama/" in DEFAULT_MODEL

    web_crew = build_crew(use_web_search=True)
    researcher, writer, reviewer = web_crew.agents
    assert len(researcher.tools) == 1
    assert researcher.tools[0].name == "DuckDuckGo Web Search"
    assert researcher.max_iter <= 5

    research_task, writing_task, review_task = web_crew.tasks
    assert "Retrieved Web Evidence" in research_task.description
    assert "Background Knowledge" in research_task.description
    assert "never fabricate" in research_task.description.lower()
    assert "Retrieved Web Evidence" in writing_task.description
    assert "verbatim" in review_task.description.lower()


def test_search_tool_success_filters_invalid_urls_and_formats_results():
    tool = DuckDuckGoSearchTool()
    sample_results = [
        {
            "title": "Relative Redirect Should Be Skipped",
            "href": "/go/v1/some-redirect",
            "body": "Should not appear.",
        },
        {
            "title": "Ad Click Should Be Skipped",
            "href": "https://www.bing.com/aclick?ld=123",
            "body": "Ad snippet.",
        },
        {
            "title": "AI in Healthcare Overview",
            "href": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11739231/",
            "body": "Generative AI supports clinical documentation and imaging.",
        },
        {
            "title": "AI in Healthcare Overview",
            "href": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11739231/",
            "body": "Duplicate URL should be skipped.",
        },
        {
            "title": "Hospital AI Adoption",
            "href": "https://www.statnews.com/2026/12/03/hospital-ai/",
            "body": "Hospitals report rapid adoption across radiology and triage.",
        },
    ]

    with patch("search_tools.DDGS") as mock_ddgs:
        mock_ddgs.return_value.text.return_value = sample_results
        output = tool._run("generative AI healthcare")

    assert "1. AI in Healthcare Overview" in output
    assert "URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11739231/" in output
    assert "2. Hospital AI Adoption" in output
    assert "URL: https://www.statnews.com/2026/12/03/hospital-ai/" in output
    assert "/go/v1/" not in output
    assert "bing.com/aclick" not in output


def test_search_tool_recovers_via_fallback_on_transient_failure():
    tool = DuckDuckGoSearchTool()
    with (
        patch("search_tools.DDGS") as mock_ddgs,
        patch("search_tools.time.sleep") as mock_sleep,
    ):
        client = mock_ddgs.return_value
        client.text.side_effect = [
            DDGSException("No results found."),
            DDGSException("No results found."),
        ]
        client.news.return_value = [
            {
                "title": "Clinical GenAI Study",
                "url": "https://example.org/clinical-genai",
                "body": "Study evaluates clinical workflow impact.",
            }
        ]

        output = tool._run("generative AI healthcare")

    assert mock_sleep.called
    assert "1. Clinical GenAI Study" in output
    assert "URL: https://example.org/clinical-genai" in output


def test_search_tool_handles_empty_results():
    tool = DuckDuckGoSearchTool()
    with patch("search_tools.DDGS") as mock_ddgs:
        client = mock_ddgs.return_value
        client.text.return_value = []
        client.news.return_value = []

        output = tool._run("nonexistent obscure topic")

    assert "No search results found" in output
    assert "Do not invent sources" in output


def test_search_tool_handles_ddgs_no_results_exception():
    tool = DuckDuckGoSearchTool()
    with (
        patch("search_tools.DDGS") as mock_ddgs,
        patch("search_tools.time.sleep"),
    ):
        client = mock_ddgs.return_value
        client.text.side_effect = DDGSException("No results found.")
        client.news.side_effect = DDGSException("No results found.")

        output = tool._run("nonexistent obscure topic")

    assert "No search results found" in output
    assert "Do not invent sources" in output


def test_search_tool_handles_search_exception():
    tool = DuckDuckGoSearchTool()
    with (
        patch("search_tools.DDGS") as mock_ddgs,
        patch("search_tools.time.sleep"),
    ):
        client = mock_ddgs.return_value
        client.text.side_effect = RuntimeError("network unreachable")
        client.news = MagicMock(side_effect=RuntimeError("network unreachable"))

        output = tool._run("generative AI healthcare")

    assert "Search unavailable: RuntimeError: network unreachable" in output
    assert "Do not invent sources" in output
