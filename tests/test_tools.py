import json

import pytest
from langchain.tools import ToolRuntime

from src.db import get_readonly_connection, run_readonly_query
from src.schemas import RequestContext
from src.tools import (
    calculate_summary_metrics,
    get_database_schema,
    run_sql_query,
)

EXPECTED_TABLES = {
    "customers",
    "sales_reps",
    "products",
    "orders",
    "order_items",
    "refunds",
}


def make_test_runtime(max_sql_rows: int = 100) -> ToolRuntime[RequestContext]:
    return ToolRuntime(
        state={"messages": []},
        context=RequestContext(user_id="test_user", max_sql_rows=max_sql_rows),
        config={},
        stream_writer=lambda _chunk: None,
        tool_call_id="test_call_1",
        store=None,
    )


def test_seeded_row_counts_and_foreign_keys() -> None:
    counts = {}
    for table in EXPECTED_TABLES:
        res = run_readonly_query(f"SELECT COUNT(*) AS n FROM {table}")
        counts[table] = res["rows"][0]["n"]
        assert counts[table] > 0

    total_rows = sum(counts.values())
    assert 750 <= total_rows <= 800

    with get_readonly_connection() as conn:
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    assert fk_violations == []


def test_date_and_refund_invariants() -> None:
    bad_cust_dates = run_readonly_query(
        """
        SELECT o.order_id
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        WHERE o.order_date < c.signup_date
        """
    )
    assert bad_cust_dates["row_count"] == 0

    bad_rep_dates = run_readonly_query(
        """
        SELECT o.order_id
        FROM orders o
        JOIN sales_reps r ON r.rep_id = o.rep_id
        WHERE o.rep_id IS NOT NULL AND o.order_date < r.hire_date
        """
    )
    assert bad_rep_dates["row_count"] == 0

    bad_refunds = run_readonly_query(
        """
        SELECT rf.refund_id
        FROM refunds rf
        JOIN orders o ON o.order_id = rf.order_id
        WHERE rf.refund_date < o.order_date
           OR o.status NOT IN ('completed', 'partially_refunded')
        """
    )
    assert bad_refunds["row_count"] == 0

    over_refunded = run_readonly_query(
        """
        SELECT o.order_id
        FROM orders o
        JOIN (
            SELECT order_id, SUM(line_total_usd) AS order_total
            FROM order_items
            GROUP BY order_id
        ) oi ON oi.order_id = o.order_id
        JOIN (
            SELECT order_id, SUM(refund_amount_usd) AS refunded_total
            FROM refunds
            GROUP BY order_id
        ) rf ON rf.order_id = o.order_id
        WHERE rf.refunded_total > oi.order_total + 0.001
        """
    )
    assert over_refunded["row_count"] == 0

    bad_partial = run_readonly_query(
        """
        SELECT o.order_id
        FROM orders o
        JOIN (
            SELECT order_id, SUM(line_total_usd) AS order_total
            FROM order_items
            GROUP BY order_id
        ) oi ON oi.order_id = o.order_id
        LEFT JOIN (
            SELECT order_id, SUM(refund_amount_usd) AS refunded_total, COUNT(*) AS n_refunds
            FROM refunds
            GROUP BY order_id
        ) rf ON rf.order_id = o.order_id
        WHERE o.status = 'partially_refunded'
          AND (rf.n_refunds IS NULL OR rf.refunded_total >= oi.order_total)
        """
    )
    assert bad_partial["row_count"] == 0


def test_get_database_schema_returns_all_six_tables() -> None:
    payload = json.loads(get_database_schema.invoke({}))
    table_names = {entry["name"] for entry in payload["tables"]}
    assert table_names == EXPECTED_TABLES


def test_run_sql_query_join_and_truncation() -> None:
    rt = make_test_runtime()
    join_sql = """
        SELECT c.region, ROUND(SUM(oi.line_total_usd), 2) AS revenue_usd
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        JOIN order_items oi ON oi.order_id = o.order_id
        WHERE o.status = 'completed'
        GROUP BY c.region
        ORDER BY revenue_usd DESC
    """
    payload = json.loads(run_sql_query.invoke({"query": join_sql, "runtime": rt}))
    assert payload["columns"] == ["region", "revenue_usd"]
    assert payload["row_count"] == 3
    assert payload["truncated"] is False

    truncated_payload = json.loads(
        run_sql_query.invoke({"query": "SELECT * FROM order_items", "runtime": rt})
    )
    assert truncated_payload["row_count"] == 100
    assert truncated_payload["truncated"] is True


@pytest.mark.parametrize(
    "write_sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders WHERE order_id = 1001",
        "INSERT INTO sales_reps VALUES (99, 'Test Rep', 'NA', '2025-01-01', 100000.0)",
        "UPDATE customers SET country = 'X' WHERE customer_id = 1",
    ],
)
def test_run_sql_query_blocks_writes_at_sqlite_layer(write_sql: str) -> None:
    country_before = run_readonly_query(
        "SELECT country FROM customers WHERE customer_id = 1"
    )["rows"][0]["country"]

    payload = json.loads(
        run_sql_query.invoke({"query": write_sql, "runtime": make_test_runtime()})
    )
    assert "error" in payload
    assert "readonly" in payload["error"].lower()

    assert run_readonly_query("SELECT COUNT(*) AS n FROM orders")["rows"][0]["n"] == 240
    assert run_readonly_query("SELECT COUNT(*) AS n FROM sales_reps")["rows"][0]["n"] == 10
    country_after = run_readonly_query(
        "SELECT country FROM customers WHERE customer_id = 1"
    )["rows"][0]["country"]
    assert country_after == country_before


def test_calculate_summary_metrics_empty_single_and_multi() -> None:
    empty_payload = json.loads(calculate_summary_metrics.invoke({"numbers": []}))
    assert "error" in empty_payload

    single_payload = json.loads(calculate_summary_metrics.invoke({"numbers": [10]}))
    assert single_payload["count"] == 1
    assert single_payload["min"] == 10.0
    assert single_payload["stdev"] is None
    assert isinstance(single_payload["mean"], float)

    multi_payload = json.loads(
        calculate_summary_metrics.invoke({"numbers": [10, 20, 30]})
    )
    assert multi_payload["count"] == 3
    assert multi_payload["sum"] == 60.0
    assert multi_payload["mean"] == 20.0
    assert multi_payload["median"] == 20.0
    assert multi_payload["stdev"] == pytest.approx(10.0)
    for key in ("min", "max", "sum", "mean", "median", "stdev"):
        assert type(multi_payload[key]) is float


def test_run_sql_query_blocks_stacked_statements() -> None:
    payload = json.loads(
        run_sql_query.invoke(
            {"query": "SELECT 1; DROP TABLE orders", "runtime": make_test_runtime()}
        )
    )
    assert "error" in payload
    assert "one statement" in payload["error"].lower()
    assert run_readonly_query("SELECT COUNT(*) AS n FROM orders")["rows"][0]["n"] == 240


@pytest.mark.parametrize(
    ("bad_sql", "expected_text"),
    [
        ("SELECT * FROM no_such_table", "no such table"),
        ("SELEC * FROM orders", "syntax error"),
    ],
)
def test_run_sql_query_returns_json_error_on_invalid_sql(
    bad_sql: str, expected_text: str
) -> None:
    payload = json.loads(
        run_sql_query.invoke({"query": bad_sql, "runtime": make_test_runtime()})
    )
    assert "error" in payload
    assert expected_text in payload["error"].lower()