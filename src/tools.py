import json
import sqlite3
import statistics

from langchain.tools import tool, ToolRuntime

from src.db import run_readonly_query

from src.schemas import RequestContext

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
def run_sql_query(query: str, runtime : ToolRuntime[RequestContext]) -> str:
    """Execute a read-only SQLite SELECT query and return column-named rows as JSON."""
    
    max_rows = runtime.context.max_sql_rows
    if runtime.stream_writer is not None:
        runtime.stream_writer(
            {"stage": "run_sql_query", "status": "running", "max_rows": max_rows}
        )
    try:
        result = run_readonly_query(query, max_rows=max_rows)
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


## ToolRuntime (the outer container of ToolRuntime[RequestContext]): Signals LangChain to inject the per-call runtime object into your @tool function automatically while hiding that parameter from the LLM's .tool_call_schema. It gives the tool access to .context, .store, .state, .config, .stream_writer, and .tool_call_id.
## [RequestContext] (the type of .context): Tells you, your editor (autocomplete), and static type checkers which schema runtime.context matches—so attributes like runtime.context.user_id and runtime.context.max_sql_rows line up with your RequestContext model in src/schemas.py.
@tool
def save_user_preference(
    key: str,
    value: str,
    runtime: ToolRuntime[RequestContext], ## A ToolRuntime container whose .context attribute is a RequestContext object
) -> str:
    """Save a lasting user preference or recurring business rule for the current user."""
    if runtime.store is None:
        return json.dumps({"error": "Long-term memory store is not configured."})

    clean_key = key.strip()
    if not clean_key:
        return json.dumps({"error": "Preference key must not be empty."})
    
    ## namespace is like folder address in a file browser. The user preferences are stored under a folder named 'user_preferences'. In that folder there are numerous userids for each user.
    namespace = ("user_preferences", str(runtime.context.user_id))
    ## .put(...) saves or overwrites a preference
    runtime.store.put(namespace, clean_key, {"value": value})
    return json.dumps(
        {
            "saved": True,
            "user_id": str(runtime.context.user_id),
            "key": clean_key,
            "value": value,
        }
    )




## ToolRuntime (the outer container of ToolRuntime[RequestContext]): Signals LangChain to inject the per-call runtime object into your @tool function automatically while hiding that parameter from the LLM's .tool_call_schema. It gives the tool access to .context, .store, .state, .config, .stream_writer, and .tool_call_id.
## [RequestContext] (the type of .context): Tells you, your editor (autocomplete), and static type checkers which schema runtime.context matches—so attributes like runtime.context.user_id and runtime.context.max_sql_rows line up with your RequestContext model in src/schemas.py.
@tool
def get_user_preferences(runtime: ToolRuntime[RequestContext]) -> str:
    """Fetch all saved preferences and business rules for the current user."""
    if runtime.store is None:
        return json.dumps({"error": "Long-term memory store is not configured."})

    ## namespace is like folder address in a file browser. The user preferences are stored under a folder named 'user_preferences'. In that folder there are numerous userids for each user.
    namespace = ("user_preferences", str(runtime.context.user_id))
    items = runtime.store.search(namespace, limit=50)
    preferences = {item.key: item.value.get("value") for item in items}
    return json.dumps(
        {
            "user_id": str(runtime.context.user_id),
            "preferences": preferences,
        }
    )