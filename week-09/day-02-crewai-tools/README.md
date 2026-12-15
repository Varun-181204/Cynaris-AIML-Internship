# W9D2 — CrewAI Tools: Web Search and Code Execution

## Objectives
- Extend a sequential CrewAI workflow (`Researcher and Data Analyst` → `Technical Writer` → `Quality Reviewer`) with a bounded DuckDuckGo web search tool (`DuckDuckGoSearchTool`) and programmatic citation provenance checks.
- Provide a restricted AST-validated arithmetic tool (`SafePythonExecutionTool`) with unit tests verifying safe expression evaluation.
- Prevent fabricated citations and unverified URLs by capping searches per run, filtering redirect/tracking URLs, and stripping unsupported URLs from generated reports.

## Architecture
`reset_search_urls()` → `Researcher and Data Analyst` → `Technical Writer` → `Quality Reviewer` → `validate_citations()` → `outputs/report_<timestamp>.md`

- **Crew process:** `Process.sequential` in `crew.py`, passing prior task outputs via `context`.
- **Agents:**
  1. **Researcher and Data Analyst** (`max_iter=3`): Uses `DuckDuckGoSearchTool` (capped at 2 searches per run) to collect titles, snippets, and direct URLs, summarizing only snippet-supported findings and evidence limitations.
  2. **Technical Writer** (`max_iter=2`): Writes a structured Markdown report (`Executive Summary`, `Key Applications`, `Potential Benefits`, `Risks`, `Limitations`, `Evidence Gaps`) from the research notes without generating a `Sources` section.
  3. **Quality Reviewer** (`max_iter=2`): Audits the draft against the research notes and returns a concise quality-control note listing potentially unsupported claims, missing evidence, and items requiring human review.
- **Post-processing in `main.py`:** Validates URLs in the writer's output against captured search URLs (`validate_citations`), replaces unsupported URLs with `[REMOVED: unverified URL]`, and appends `## Verified Search Sources`, `## Programmatic Citation Validation`, and `## Review Status`.

## Tools
- **`DuckDuckGoSearchTool` (`search_tools.py`, tool name `duckduckgo_web_search`):** Attached to the Researcher in `crew.py`. Queries `DDGS().text(..., max_results=10)`, enforces a strict maximum of 2 searches per workflow run, filters out redirect/tracking/non-HTTP(S) URLs, records up to 5 valid results per search, and tracks captured URLs and metadata for `main.py`.
- **`SafePythonExecutionTool` (`tools/safe_code_tool.py`, tool name `safe_python_calculator`):** Evaluates a single AST-validated arithmetic expression (max 500 characters) using an allowlist of math functions and empty `__builtins__`. Verified by unit tests in `tests/test_safe_code_tool.py` (not attached to the Researcher in `crew.py`, since the research task notes no calculation is needed).

## Setup (Windows PowerShell)
Use the workspace virtual environment (`.venv-w9`) or create one and install dependencies:
```powershell
python -m pip install -r requirements.txt
```

Ensure local Ollama is running with the configured model pulled (default `llama3.2:3b`):
```powershell
ollama pull llama3.2:3b
```

## Environment Variables
Configured via `.env` (see `.env.example`):
- `MODEL` — CrewAI/LiteLLM model identifier (default: `ollama/llama3.2:3b`)
- `OLLAMA_BASE_URL` — Local Ollama server URL (default: `http://localhost:11434`)

## Execution
```powershell
python main.py --topic "How generative AI is used in healthcare"
```
`--topic` defaults to `"How generative AI is used in healthcare"` if omitted.

## Generated Reports
Reports are saved to `outputs/report_<YYYYMMDD_HHMMSS>.md` (for example, `outputs/report_20261215_091646.md`). Each file contains the cleaned report, `## Quality Review`, `## Verified Search Sources`, `## Programmatic Citation Validation`, and `## Review Status`.

## Tests
```powershell
python -m pytest tests/ -q
```
The test suite (`8` tests total) runs offline without calling Ollama or live DuckDuckGo endpoints:
- `tests/test_safe_code_tool.py` (5 tests): arithmetic evaluation, `sqrt`/`round`, import rejection, `open()` rejection, and assignment rejection.
- `tests/test_search_and_validation.py` (3 tests): 2-search cap and counter reset, invalid redirect/tracking URL rejection vs. valid URL retention, and unsupported URL removal plus `SOURCE CAPTURE PASSED` validation status.

## Safety and Limitations
- See `docs/tool_safety.md` for details on `SafePythonExecutionTool` and `DuckDuckGoSearchTool` restrictions.
- `SafePythonExecutionTool` uses AST allowlisting and empty `__builtins__`; it is restricted expression evaluation, not an OS-level sandbox.
- DuckDuckGo availability and snippet quality vary, and URL provenance validation does not independently verify webpage contents or factual accuracy; human review is required.
