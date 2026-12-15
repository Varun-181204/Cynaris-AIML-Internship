
import os

from dotenv import load_dotenv
from crewai import Agent, Crew, Process, Task, LLM

from search_tools import DuckDuckGoSearchTool

load_dotenv()

local_llm = LLM(
    model=os.getenv("MODEL", "ollama/llama3.2:3b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    api_key="ollama",
    temperature=0.1,
)


def build_crew(topic: str) -> Crew:
    search_tool = DuckDuckGoSearchTool()

    researcher = Agent(
        role="Researcher and Data Analyst",
        goal="Collect relevant research evidence from actual search results.",
        backstory=(
            "You are a cautious research analyst. "
            "You report only information supported by the search tool. "
            "You never invent sources, titles, URLs, statistics, or findings. "
            "If evidence is missing, explicitly say so."
        ),
        tools=[search_tool],
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
    )

    writer = Agent(
        role="Technical Writer",
        goal="Prepare a structured report from the researcher's evidence.",
        backstory=(
            "You are a technical writer. Accuracy is more important than "
            "completeness. Never use outside knowledge to fill evidence gaps. "
            "Never invent citations, URLs, statistics, or organizations."
        ),
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
        max_iter=2,
    )

    reviewer = Agent(
        role="Quality Reviewer",
        goal="Identify weaknesses and unsupported statements in the draft.",
        backstory=(
            "You are a cautious quality reviewer. Do not claim that a source "
            "or fact is verified unless the supplied research notes support it. "
            "Clearly identify uncertainty and missing evidence."
        ),
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
        max_iter=2,
    )

    research = Task(
        description=(
            "Research the topic: {topic}.\n\n"
            "Use no more than two focused web searches.\n"
            "Use only the search tool for evidence collection.\n"
            "Record the exact titles, snippets, and URLs returned by the tool.\n"
            "Summarize only findings supported by those snippets.\n"
            "Do not invent facts, statistics, source details, or URLs.\n"
            "If a search returns no results, report that limitation.\n"
            "No calculation is needed for this research task.\n\n"
            "Organize your response into:\n"
            "1. Research findings\n"
            "2. Evidence limitations\n"
            "3. Source ledger"
        ),
        expected_output=(
            "Research notes with evidence-supported findings, limitations, "
            "and exact source details returned by the search tool."
        ),
        agent=researcher,
    )

    writing = Task(
        description=(
            "Write a Markdown report about {topic} using ONLY the "
            "Researcher's task output.\n\n"
            "Include:\n"
            "1. Executive Summary\n"
            "2. Key Applications\n"
            "3. Potential Benefits\n"
            "4. Risks\n"
            "5. Limitations\n"
            "6. Evidence Gaps\n\n"
            "Do not create a Sources section. The Python program will "
            "append the actual search source records separately.\n"
            "Do not invent statistics, organizations, facts, or URLs.\n"
            "If the research notes do not support a claim, omit it."
        ),
        expected_output=(
            "A structured Markdown report based only on the research notes, "
            "without a generated Sources section."
        ),
        agent=writer,
        context=[research],
    )

    review = Task(
        description=(
            "Review the technical writer's report using the research notes.\n\n"
            "Identify claims that appear unsupported or need human verification. "
            "Do not invent sources or URLs. Do not claim that citations were "
            "verified by opening webpages. Do not rewrite the report.\n\n"
            "Return a concise quality-control note containing:\n"
            "1. Potentially unsupported claims\n"
            "2. Missing evidence\n"
            "3. Items requiring human review"
        ),
        expected_output=(
            "A concise quality-control note identifying evidence gaps "
            "and claims requiring human review."
        ),
        agent=reviewer,
        context=[research, writing],
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research, writing, review],
        process=Process.sequential,
        verbose=True,
    )


def run(topic: str):
    if not topic.strip():
        raise ValueError("Research topic cannot be empty.")

    return build_crew(topic).kickoff(inputs={"topic": topic})
