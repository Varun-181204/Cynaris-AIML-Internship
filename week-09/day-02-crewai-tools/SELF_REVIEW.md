# W9D2 Self-Review

## Implementation Status
- [x] Three sequential agents configured in `crew.py` with roles, goals, backstories, and bounded `max_iter` (`Researcher and Data Analyst`, `Technical Writer`, `Quality Reviewer`).
- [x] Three tasks (`research`, `writing`, `review`) assigned sequentially with `context` handoffs.
- [x] `DuckDuckGoSearchTool` (`search_tools.py`) integrated with URL filtering, search result tracking, a strict 2-search limit per workflow run (`_MAX_SEARCHES_PER_RUN = 2`), and counter/ledger reset via `reset_search_urls()`.
- [x] `SafePythonExecutionTool` (`tools/safe_code_tool.py`) implemented with AST allowlisting and empty `__builtins__` (kept standalone and unit-tested; not attached to `crew.py` because the research prompt specifies no calculation is needed).
- [x] Programmatic citation provenance check (`validate_citations`, `build_source_section`, `build_validation_section`) in `main.py` strips unsupported URLs, appends captured search records separately, and reports `SOURCE CAPTURE PASSED: Search records were collected and appended separately. Factual claims still require human review.` when no unverified URLs remain and search records were collected.

## Testing Summary
- Command run: `python -m pytest tests/ -q`
- Result: **8 passing tests** (`tests/test_safe_code_tool.py`: 5 tests; `tests/test_search_and_validation.py`: 3 tests).
- Coverage includes arithmetic/math evaluation, syntax/import/file/assignment rejection, blocking a 3rd search call, counter/state reset, rejecting redirect/tracking/non-HTTP URLs, retaining valid URLs, and removing unsupported URLs from reports.
- Note: Unit tests mock `DDGS` and do not invoke the live Ollama LLM or external webpages.

## Evidence
- Generated historical report artifacts present in `outputs/` (e.g., `outputs/report_20261214_231327.md` through `outputs/report_20261215_091646.md` from earlier runs prior to the latest code edits).
- Full CrewAI workflow was not re-run after the latest `search_tools.py` and `main.py` updates.
- No external review or live webpage-content verification has been performed.

## Known Limitations
- URL provenance checking only confirms whether URLs in the draft match URLs returned by `DuckDuckGoSearchTool`; it does not open webpages or verify factual claims inside snippets or reports.
- Local `ollama/llama3.2:3b` may still overgeneralize or include unsupported statements in prose, requiring human review of the final report and `Quality Review` notes.
- `DuckDuckGoSearchTool` relies on public `ddgs` responses, which can vary with network conditions or rate limits.
- `SafePythonExecutionTool` restricts Python AST syntax and builtins rather than providing OS-level isolation.

## Pending Checklist
- [ ] Re-run `python main.py` after final edits and inspect the newly generated report.
- [ ] Capture evidence screenshots if required for submission.
- [ ] Commit and push changes per repository workflow.
