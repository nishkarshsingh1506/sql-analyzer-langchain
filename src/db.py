from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any

from src.config import DB_PATH, MAX_SQL_ROWS


# Python's with ... as conn: syntax only works on objects called context managers—objects 
# that implement two special methods: __enter__() (setup) and __exit__() (cleanup).
# A function that contains yeild statement is a generator function.
# To convert a generator function into a context manager-object you need @contextmanager
# @contextmanager turns a generator function  by auto-creating the two methods `with` expects:
#   - __enter__(): runs setup code UP TO `yield` and hands `conn` to the `with` block
#   - __exit__():  resumes code AFTER `yield` (running `finally`) when the `with` block ends,
#                  even if an exception happened inside the `with` block.
@contextmanager
## Return Part - 
## sqlite3.Connection — what yield conn hands out to the with block.
## None — nothing is sent back into the generator via .send().
## None — the function has no return value at the end.
def get_readonly_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """
    Open a short-lived, read-only SQLite connection and always close it.
    giving every query its own connection and releasing the file lock in finally."""
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Database not found at {resolved}. Run: python -m data.seed_db"
        )

    # .as_uri() converts Windows drive paths and spaces into a valid file:/// URI.
    readonly_uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(readonly_uri, uri=True)

    ## By default, SQLite returns every row as a plain positional tuple—for example, 
    ## (1001, 1, "completed"), with zero column labels attached
    ## What below statement tells SQLite - For every row fetched on this connection, wrap it in a 
    ## sqlite3.Row object instead of a plain tuple. This lets you write dict(row) later and get 
    ## {"order_id": 1001, "customer_id": 1, "status": "completed"} cleanly.
    conn.row_factory = sqlite3.Row
    try:
        ## If we use return, then execution will return connection and move to next statement which is conn.close()
        ## Using yield conn turns the function into a pause-and-resume generator.
        ## When we execute with get_readonly_connection(db_path) as conn: 
        ## It opens conn and pauses at yield conn, lending the open connection to the with block.
        ## Only after the with block exits—whether normally or because a SQL error crashed it—does Python 
        ## resume the function right after yield, entering finally: conn.close()
        yield conn
    finally:
        conn.close()


def run_readonly_query(
    query: str,
    params: tuple[Any, ...] = (), ## Optional values that fill ? placeholders in the query (defaults to empty tuple ()). Using placeholders instead of pasting values straight into the SQL string keeps quoting safe and avoids SQL injection.
    *, ## A Python rule meaning everything after it must be passed by name (e.g., max_rows=50), not by position.
    db_path: Path = DB_PATH,
    max_rows: int = MAX_SQL_ROWS,
) -> dict[str, Any]: ## Returns a dictionary with string keys and mixed value types (list, int, bool)
    """Execute a read-only query and return column-named rows."""
    with get_readonly_connection(db_path) as conn:
        cursor = conn.execute(query, params)

        ## cursor.description is a sequence of metadata tuples—one per column returned—where col[0] is the column name (the other positions are unused in SQLite).
        columns = [col[0] for col in cursor.description] if cursor.description else []

        ## Instead of fetchall() using fetchmany to restric records returned
        fetched = cursor.fetchmany(max_rows + 1)

    truncated = len(fetched) > max_rows
    ## dict(row) works because get_readonly_connection sets conn.row_factory = sqlite3.Row
    rows = [dict(row) for row in fetched[:max_rows]]
    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


def run_sql_query(query: str) -> str:
    """Execute a read-only SQLite SELECT query and return column-named rows as JSON."""
    try:
        result = run_readonly_query(query)
        return json.dumps(result)
    except (sqlite3.Error, FileNotFoundError) as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

