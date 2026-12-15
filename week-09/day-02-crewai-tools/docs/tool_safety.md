# Tool Safety

This document describes the safety boundaries enforced in `tools/safe_code_tool.py` (`SafePythonExecutionTool`) and `search_tools.py` (`DuckDuckGoSearchTool`).

## 1. `SafePythonExecutionTool` (`safe_python_calculator`)

`SafePythonExecutionTool` evaluates a single mathematical expression in Python using AST allowlisting and an empty `__builtins__` scope (`{"__builtins__": {}}`). It is a restricted expression evaluator, **not** an OS-level sandbox or general-purpose Python interpreter.

### Restrictions
- **Length limit:** Rejects expressions longer than 500 characters.
- **Single-expression parsing:** Parses input with `ast.parse(code, mode="eval")`; multi-line scripts and statements are rejected.
- **No builtins:** Executes `eval(compile(...), {"__builtins__": {}}, _ALLOWED)`, preventing access to Python's default builtins.
- **Positional arguments only:** Rejects function calls that include keyword arguments (`node.keywords`).
- **Finite numeric output check:** Rejects `int`/`float` results that fail `math.isfinite(result)` (such as `inf` or `nan`).

### Allowed Operations
- **AST node types:** `Expression`, `Constant`, `BinOp`, `UnaryOp`, `Add` (`+`), `Sub` (`-`), `Mult` (`*`), `Div` (`/`), `FloorDiv` (`//`), `Mod` (`%`), `Pow` (`**`), `USub` (`-x`), `UAdd` (`+x`), `Call`, `Name`, `Load`, `List`, and `Tuple`.
- **Approved functions (`_ALLOWED`):** `abs`, `round`, `min`, `max`, `sum`, `sqrt`, `ceil`, `floor`, `log`, `log10`.

### Rejected Operations
- Expressions exceeding 500 characters.
- Statements, assignments (`x = 5`), control flow (`if`, `for`, `while`), and function/class definitions.
- `import` / `__import__` statements or calls.
- Attribute access (e.g., `obj.attr`), subscripts, lambdas, and comprehensions.
- Disallowed identifiers or builtins such as `open`, `exec`, `eval`, `os`, or `sys`.
- Keyword arguments in function calls.
- Non-finite results (`inf`, `-inf`, `nan`) and runtime calculation errors (e.g., division by zero, returned as `Calculation error: ...`).

---

## 2. `DuckDuckGoSearchTool` (`duckduckgo_web_search`)

`DuckDuckGoSearchTool` retrieves public web search results via `DDGS().text(query, max_results=10)` and keeps up to 5 validated results per call.

### Two-Search Limit Per Workflow Run
- Enforces `_MAX_SEARCHES_PER_RUN = 2` using a module-level counter (`_SEARCH_CALL_COUNT`).
- Increments `_SEARCH_CALL_COUNT` on each `_run` invocation; any 3rd (or subsequent) call in the same run is rejected immediately with:
  `Search rejected: maximum of 2 DuckDuckGo searches allowed per workflow run. Do not invent sources.`
- `reset_search_urls()` clears `_SEARCH_RESULTS` and resets `_SEARCH_CALL_COUNT` to `0`; `main.py` calls `reset_search_urls()` at the beginning of each workflow run.

### URL Filtering and Provenance Tracking
Before a search result is returned to the agent or stored in `_SEARCH_RESULTS`, its `href` is parsed with `urllib.parse.urlparse` and rejected if any of the following hold:
- Scheme is not `http` or `https` (blocks relative paths, `ftp://`, `javascript:`, etc.).
- Missing network location (`not parsed.netloc`).
- Path contains `/go/` (blocks redirect wrappers).
- Path starts with `/aclick` (blocks ad-click tracking URLs).
- Hostname is `bing.com` or `www.bing.com`.
- Query string contains `uddg` (blocks DuckDuckGo redirect URLs).

Valid URLs are stored in `_SEARCH_RESULTS` (`title`, `snippet`, `url`) so `main.py` (`validate_citations`) can strip any URL from the writer's report that was not returned by the search tool and append the captured records under `## Verified Search Sources`.
