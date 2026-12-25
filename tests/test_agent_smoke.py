import importlib
import json

import pytest
from langchain.tools import ToolRuntime
from langgraph.store.memory import InMemoryStore

import src.agent as agent_mod
from src.schemas import RequestContext
from src.tools import get_user_preferences, run_sql_query, save_user_preference


def make_runtime(
    *,
    user_id: str = "alice",
    max_sql_rows: int = 100,
    store: InMemoryStore | None = None,
    stream_writer=None,
) -> ToolRuntime[RequestContext]:
    return ToolRuntime(
        state={"messages": []},
        context=RequestContext(user_id=user_id, max_sql_rows=max_sql_rows),
        config={},
        stream_writer=stream_writer or (lambda _chunk: None),
        tool_call_id="smoke_call_1",
        store=store,
    )


@pytest.mark.parametrize(
    ("tool_obj", "expected_visible_fields"),
    [
        (run_sql_query, {"query"}),
        (save_user_preference, {"key", "value"}),
        (get_user_preferences, set()),
    ],
)
def test_runtime_hidden_from_tool_call_schema(
    tool_obj, expected_visible_fields: set[str]
) -> None:
    visible_fields = set(tool_obj.tool_call_schema.model_fields.keys())
    assert "runtime" not in visible_fields
    assert visible_fields == expected_visible_fields


def test_run_sql_query_respects_context_max_sql_rows_and_streams() -> None:
    events: list[dict] = []
    rt = make_runtime(max_sql_rows=3, stream_writer=events.append)

    payload = json.loads(
        run_sql_query.invoke({"query": "SELECT * FROM order_items", "runtime": rt})
    )
    assert payload["row_count"] == 3
    assert payload["truncated"] is True
    assert events == [{"stage": "run_sql_query", "status": "running", "max_rows": 3}]


def test_preference_tools_isolate_users_and_handle_errors() -> None:
    store = InMemoryStore()
    rt_alice = make_runtime(user_id="alice", store=store)
    rt_bob = make_runtime(user_id="bob", store=store)

    saved = json.loads(
        save_user_preference.invoke(
            {
                "key": "excluded_order_status",
                "value": "cancelled",
                "runtime": rt_alice,
            }
        )
    )
    assert saved["saved"] is True

    alice_prefs = json.loads(get_user_preferences.invoke({"runtime": rt_alice}))
    bob_prefs = json.loads(get_user_preferences.invoke({"runtime": rt_bob}))
    assert alice_prefs["preferences"] == {"excluded_order_status": "cancelled"}
    assert bob_prefs["preferences"] == {}

    empty_key = json.loads(
        save_user_preference.invoke({"key": "   ", "value": "x", "runtime": rt_alice})
    )
    assert "error" in empty_key

    no_store = json.loads(
        get_user_preferences.invoke({"runtime": make_runtime(store=None)})
    )
    assert "error" in no_store


def test_agent_module_import_has_no_api_key_side_effect(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reloaded = importlib.reload(agent_mod)
    assert callable(reloaded.build_sql_agent)