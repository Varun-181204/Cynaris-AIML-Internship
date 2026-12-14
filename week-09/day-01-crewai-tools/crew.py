"""CrewAI agents, tasks, and sequential crew configuration."""
import os
from crewai import Agent, Crew, LLM, Process, Task

from search_tools import DuckDuckGoSearchTool


DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "ollama/llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def build_crew(use_web_search: bool = False) -> Crew:
    """Build the Researcher -> Writer -> Reviewer sequential crew."""
    llm = LLM(
        model=DEFAULT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        max_tokens=750,
        timeout=120,
    )

    researcher_tools = (
        [DuckDuckGoSearchTool(max_usage_count=2)] if use_web_search else []
    )

    researcher = Agent(
        role="Research Analyst",
        goal=(
            "Gather accurate information about {topic}, explicitly distinguishing "
            "retrieved web evidence from background knowledge, and never invent URLs or citations."
        ),
        backstory=(
            "You are a disciplined research analyst. You strictly separate retrieved "
            "search evidence (with exact tool-returned URLs) from your own background "
            "knowledge, and you never fabricate URLs, paper titles, or citations."
        ),
        llm=llm,
        tools=researcher_tools,
        verbose=True,
        allow_delegation=False,
        max_iter=3 if use_web_search else 2,
        max_retry_limit=1,
    )

    writer = Agent(
        role="Research Writer",
        goal=(
            "Turn the research brief about {topic} into a clear, concise report "
            "that preserves only exact source URLs returned in the brief."
        ),
        backstory=(
            "You are an experienced technical writer who explains subjects clearly. "
            "You never invent facts, citations, or URLs, and you keep only source links "
            "explicitly present in the research brief."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=2,
        max_retry_limit=1,
    )

    reviewer = Agent(
        role="Quality Reviewer",
        goal=(
            "Verify that the report about {topic} is accurate, concise, separates "
            "retrieved evidence from background knowledge, and keeps only search-returned URLs."
        ),
        backstory=(
            "You are a strict editorial reviewer. You remove any URL, citation, or "
            "publication claim not verbatim in the research brief's retrieved evidence, "
            "flag unsupported statements, and keep reviewer notes concise without repetition."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=2,
        max_retry_limit=1,
    )

    if use_web_search:
        research_description = (
            "Research the topic: {topic}. Cover definition, major applications, benefits, "
            "limitations/risks, and recent developments. Run ONE focused search query for "
            "'{topic}' using the DuckDuckGo Web Search tool.\n"
            "Structure your brief into two explicit sections:\n"
            "1. Retrieved Web Evidence: list only findings supported by the search tool, "
            "with the exact titles and exact URLs returned by the tool. If the search tool "
            "returns no results or fails, write 'No verified web sources retrieved' and include zero URLs.\n"
            "2. Background Knowledge: provide concise general context from your own knowledge "
            "without adding URLs, DOIs, or citation claims.\n"
            "Keep the brief concise and never fabricate URLs, publications, or source claims."
        )
        research_expected = (
            "A concise research brief with separate 'Retrieved Web Evidence' (exact "
            "tool-returned titles and URLs, or explicit failure notice) and 'Background Knowledge' sections."
        )
    else:
        research_description = (
            "Research the topic: {topic} using your existing background knowledge only "
            "(web search is disabled). Cover definition, major applications, benefits, "
            "limitations/risks, and general developments. Label all content as Background "
            "Knowledge requiring independent verification. Do NOT include any URLs, DOIs, "
            "or fabricated publication titles or references."
        )
        research_expected = (
            "A concise research brief clearly labeled as Background Knowledge with key findings, "
            "benefits, limitations/risks, and zero invented URLs or citations."
        )

    research_task = Task(
        description=research_description,
        expected_output=research_expected,
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Using only the research brief, write a clear, concise report about {topic} "
            "with headings: Introduction, Key Findings, Practical Applications, Benefits, "
            "Limitations and Risks, Conclusion, and Sources.\n"
            "Clearly distinguish Retrieved Web Evidence from Background Knowledge. "
            "In Sources, include ONLY exact URLs and titles copied verbatim from the "
            "research brief's Retrieved Web Evidence; if none exist, write "
            "'No verified web sources retrieved.' Never add new URLs, DOIs, or references."
        ),
        expected_output=(
            "A concise structured report preserving only exact source URLs from the "
            "research brief, or explicitly stating none were retrieved."
        ),
        agent=writer,
        context=[research_task],
    )

    review_task = Task(
        description=(
            "Check the draft report against the research brief for {topic}. "
            "Remove any URL, citation, or publication reference that does not appear verbatim "
            "in the research brief's Retrieved Web Evidence. Ensure retrieved evidence and "
            "background knowledge are clearly distinguished, and remove redundant bullets. "
            "Return the corrected final report followed by a 'Reviewer Notes' section with "
            "3 to 5 concise, non-repetitive bullets on checks performed and remaining limitations."
        ),
        expected_output=(
            "The corrected final report preserving only search-returned source links, "
            "followed by 3 to 5 concise Reviewer Notes."
        ),
        agent=reviewer,
        context=[research_task, writing_task],
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, writing_task, review_task],
        process=Process.sequential,
        verbose=True,
    )
