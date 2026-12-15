# Week 9 — CrewAI Multi-Agent Research Crew

## Overview
A sequential CrewAI workflow with three agents:
1. **Research Analyst** — gathers findings about a topic.
2. **Research Writer** — turns findings into a structured report.
3. **Quality Reviewer** — checks clarity, completeness, factual consistency, and unsupported claims.

The project can run with the researcher's built-in knowledge or with DuckDuckGo web search.

## Architecture
`Research Analyst → Research Writer → Quality Reviewer → Final Report`

CrewAI uses a sequential process: each task runs in order, and later tasks receive earlier task outputs as context.

## Technology
- CrewAI — agents, tasks, and crew orchestration.
- Ollama — local Llama 3.2 3B model.
- DDGS — DuckDuckGo web search.
- Pytest — configuration tests.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv-w9
.\.venv-w9\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
```

Ensure the Ollama service is running. If `ollama list` works, the local Ollama service is generally available; do not start a second server if port 11434 is already occupied.

## Run
```powershell
# Run both modes for a fair comparison
python main.py --mode both

# Run without web search
python main.py --mode no-web

# Run with web search
python main.py --mode web

# Supply a different topic
python main.py --mode both --topic "Responsible AI in education"
```

Generated reports and comparison notes are saved in `outputs/`.

## Web search and limitations
DuckDuckGo search does not require a paid API key. Search results depend on internet access and provider availability. If search fails, the tool reports the failure; the crew must not claim that sources were retrieved. Search snippets and links should be checked before relying on them. The local 3B model may produce incomplete or inaccurate answers, so human review is important.

## Testing
```powershell
pytest -q
```
Tests validate the three-agent configuration, task count, sequential process, and web-search tool configuration. They do not make paid API calls or run the LLM.

## Output improvement review
Compare the two generated reports:
- Are web-enabled claims supported by retrieved links?
- Does the web-enabled report contain more specific or current evidence?
- Are there unsupported or contradictory claims?
- Does the reviewer identify limitations?

Do not assume the web-enabled output is automatically more accurate; inspect the sources.

## Viva preparation
**1. Sequential vs hierarchical process**
- Sequential: tasks execute in a predefined order; each task can use prior task outputs.
- Hierarchical: a manager agent assigns and coordinates work among agents and evaluates task completion.

**2. How does CrewAI handle agent communication?**
Agents communicate through task descriptions, shared context, and task outputs. In a sequential crew, later tasks receive the outputs of earlier tasks when context is provided.

**3. When use CrewAI over a single LangChain agent?**
Use CrewAI when a workflow benefits from multiple specialized roles, explicit task handoffs, and a coordinated process. A single agent is often simpler for a small, self-contained task.

## Self-review checklist
- [ ] Three agents have roles, goals, and backstories.
- [ ] Three tasks are assigned to the appropriate agents.
- [ ] Sequential crew runs successfully.
- [ ] Web search tool is attached to the Research Analyst.
- [ ] Both no-web and web-enabled reports are generated.
- [ ] Output comparison is reviewed and documented.
- [ ] Pytest passes.
- [ ] Screenshots of terminal output and generated reports are captured.
- [ ] CIA code review completed and feedback addressed.
- [ ] Two descriptive commits pushed and PR opened.
