"""
Basic tools for the Frontier assistant (Claude Sonnet).

Tools:
  - get_current_time: Returns current UTC datetime.
  - calculate: Safely evaluates a math expression.
  - search_web: Stub that returns mock search results.
    (Replace with real search API key if available.)
"""

import datetime
import ast
import operator
import os
from typing import Any


# ── Tool implementations ────────────────────────────────────────────────────────

def get_current_time(timezone: str = "UTC") -> str:
    """Return the current date and time."""
    now = datetime.datetime.utcnow()
    return f"Current time (UTC): {now.strftime('%Y-%m-%d %H:%M:%S UTC')}"


def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Uses AST parsing to prevent code injection.
    """
    # Allowed operators
    _ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return _ops[type(node.op)](_eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp):
            return _ops[type(node.op)](_eval(node.operand))
        else:
            raise ValueError(f"Unsupported expression: {type(node)}")

    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval(tree.body)
        return f"Result: {expression} = {result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error evaluating expression: {e}"


def search_web(query: str) -> str:
    """
    Web search stub. Returns mock results for demonstration.
    In production: integrate with Brave Search / SerpAPI / Tavily.
    """
    # Mock results keyed by common query patterns
    mock_db = {
        "weather": "Mock result: Current weather varies by location. Please check weather.com for live data.",
        "news": "Mock result: For latest news, visit reuters.com or bbc.com.",
        "stock": "Mock result: Stock prices change constantly. Check finance.yahoo.com for live data.",
        "price": "Mock result: Prices vary. Please check the retailer's website for current pricing.",
    }
    query_lower = query.lower()
    for keyword, result in mock_db.items():
        if keyword in query_lower:
            return result
    return (
        f"Mock search result for '{query}': "
        "In a production deployment, this would return real search results. "
        "Consider integrating Tavily, Brave Search, or SerpAPI."
    )


# ── Anthropic tool schema ───────────────────────────────────────────────────────

TOOLS_SCHEMA = [
    {
        "name": "get_current_time",
        "description": "Get the current date and time in UTC.",
        "input_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Timezone name (default: UTC)",
                }
            },
            "required": [],
        },
    },
    {
        "name": "calculate",
        "description": "Evaluate a mathematical expression safely. Use for arithmetic, algebra, percentages.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A Python-style math expression, e.g. '2 ** 10 + 5 * 3'",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "search_web",
        "description": "Search the web for current information about a topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                }
            },
            "required": ["query"],
        },
    },
]

# ── Tool dispatcher ─────────────────────────────────────────────────────────────

TOOL_MAP = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_web": search_web,
}


def dispatch_tool(name: str, inputs: dict) -> str:
    """Execute a tool by name with given inputs."""
    if name not in TOOL_MAP:
        return f"Error: Unknown tool '{name}'"
    try:
        return TOOL_MAP[name](**inputs)
    except Exception as e:
        return f"Error executing tool '{name}': {e}"
