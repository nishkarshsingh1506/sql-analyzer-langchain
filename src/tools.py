import json
import sqlite3
import statistics

from langchain_core.tools import tool

from src.db import run_readonly_query

## @tool converts any python function into StructuredTool (a subclass of BaseTool), which means it automatically implements the Runnable protocol from 1.2 (.invoke(), .batch(), .stream(), .ainvoke(), |, .with_retry(), and RunnableConfig)
## The function's __name__ becomes .name, its docstring becomes .description (which guides the LLM on when and how to call the tool—and @tool raises a ValueError if you omit the docstring without passing an explicit description)
## It generates the input schema automatically - it constructs a Pydantic BaseModel subclass and attaches it to .args_schema parameter of the tool.
## Pydantic input validation before execution. When an LLM outputs malformed arguments (such as passing "twenty" where limit: int is expected, Pydantic validates and coerces the values before your Python body runs
## Refer notes 1.5 Tools & Runtime Injection
@tool
def get_database_schema() -> str:
    """Return table names and CREATE TABLE DDL statements for the analytics database."""
    try:
        result = run_readonly_query(
            """
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'table'
              AND sql IS NOT NULL
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        )
        return json.dumps({"tables": result["rows"]})
    except (sqlite3.Error, FileNotFoundError) as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})



## @tool converts any python function into StructuredTool (a subclass of BaseTool), which means it automatically implements the Runnable protocol from 1.2 (.invoke(), .batch(), .stream(), .ainvoke(), |, .with_retry(), and RunnableConfig)
## The function's __name__ becomes .name, its docstring becomes .description (which guides the LLM on when and how to call the tool—and @tool raises a ValueError if you omit the docstring without passing an explicit description)
## It generates the input schema automatically - it constructs a Pydantic BaseModel subclass and attaches it to .args_schema parameter of the tool.
## Pydantic input validation before execution. When an LLM outputs malformed arguments (such as passing "twenty" where limit: int is expected, Pydantic validates and coerces the values before your Python body runs
## Refer notes 1.5 Tools & Runtime Injection
@tool
def run_sql_query(query: str) -> str:
    """Execute a read-only SQLite SELECT query and return column-named rows as JSON."""
    try:
        result = run_readonly_query(query)
        return json.dumps(result)
    except (sqlite3.Error, FileNotFoundError) as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


@tool
def calculate_summary_metrics(numbers: list[float]) -> str:
    """Compute count, min, max, sum, mean, median, and sample stdev for a list of numbers."""
    if not numbers:
        return json.dumps(
            {"error": "Cannot calculate summary metrics for an empty list."}
        )

    values = [float(n) for n in numbers]
    summary = {
        "count": len(values),
        "min": float(min(values)),
        "max": float(max(values)),
        "sum": float(sum(values)),
        "mean": float(statistics.mean(values)),
        "median": float(statistics.median(values)),
        "stdev": float(statistics.stdev(values)) if len(values) >= 2 else None,
    }
    return json.dumps(summary)