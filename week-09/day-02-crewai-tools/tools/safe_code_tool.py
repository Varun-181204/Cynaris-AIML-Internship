import ast
import math
from typing import Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool

_ALLOWED = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum,
            "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor,
            "log": math.log, "log10": math.log10}
_NODES = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
          ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
          ast.Call, ast.Name, ast.Load, ast.List, ast.Tuple)

class SafeCodeInput(BaseModel):
    code: str = Field(..., description="One arithmetic Python expression")

class SafePythonExecutionTool(BaseTool):
    name: str = "safe_python_calculator"
    description: str = ("Evaluate one restricted arithmetic expression. Supports numeric "
                        "operators and abs, round, min, max, sum, sqrt, ceil, floor, log, log10. "
                        "No imports, file access, network, assignments, or arbitrary Python.")
    args_schema: Type[BaseModel] = SafeCodeInput

    def _run(self, code: str) -> str:
        if len(code) > 500:
            return "Rejected: expression exceeds 500 characters."
        try:
            tree = ast.parse(code, mode="eval")
        except SyntaxError:
            return "Rejected: provide one valid Python expression."
        for node in ast.walk(tree):
            if not isinstance(node, _NODES):
                return f"Rejected: unsupported syntax ({type(node).__name__})."
            if isinstance(node, ast.Name) and node.id not in _ALLOWED:
                return f"Rejected: name '{node.id}' is not allowed."
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED or node.keywords:
                    return "Rejected: only approved functions with positional arguments are allowed."
        try:
            result = eval(compile(tree, "<safe-expression>", "eval"),
                          {"__builtins__": {}}, _ALLOWED)
            if isinstance(result, (int, float)) and not math.isfinite(result):
                return "Rejected: result is not finite."
            return f"Result: {result}"
        except Exception as exc:
            return f"Calculation error: {type(exc).__name__}: {exc}"
