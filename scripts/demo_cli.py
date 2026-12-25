"""
scripts/demo_cli.py — End-to-End Manual Verification Script for Milestone 2

What this script does overall:
    This is a command-line test runner (not part of the reusable `src/` library)
    that sends real requests to OpenAI through the LangChain agent built in
    `src/agent.py`. It executes 6 checks against the seeded SQLite database to
    verify that LangChain's state, memory, context, and structured-output wiring
    all work together properly:

    1. Call 1 (alice, chat_1): Saves a long-term preference in `store`, attaches
       a Pydantic `AnalysisPlan` to `SQLAgentState.current_plan`, and runs a
       multi-table join query.
    2. Call 2 (alice, chat_1): Uses the SAME `thread_id` to confirm short-term
       memory (`checkpointer=InMemorySaver()`) recalls Call 1's conversation and
       keeps `current_plan` intact without us manually resending old messages.
    3. Call 3 (alice, chat_2): Switches to a NEW `thread_id` for the SAME user
       to confirm short-term chat history is wiped/isolated while long-term user
       preferences in `store` (`("users", "alice")`) still carry over.
    4. Call 4 (bob, chat_3): Switches BOTH `user_id` and `thread_id` to confirm
       Bob sees neither Alice's chat history nor Alice's saved preferences.
    5. Call 5 (alice, chat_4): Passes `max_sql_rows=3` via `RequestContext` to
       confirm runtime metadata actually limits the rows returned by
       `run_sql_query` (and reports `truncated=True`).
    6. Call 6 (separate agent): Rebuilds an agent with `response_format=SQLAnswer`
       to confirm `result["structured_response"]` comes back as a validated
       Pydantic `SQLAnswer` object instead of only free-form text.

How to run (from the `sql_analyzer_lc/` project root):
    python -m scripts.demo_cli

    Why `-m`? Using `-m` runs this file as a module inside the project root so
    Python can resolve imports like `from src.agent import build_sql_agent`.
    Running `python scripts/demo_cli.py` directly can fail with `ModuleNotFoundError`.

Note on cost and persistence:
    - Each run makes real OpenAI API calls (configured by `MODEL_ID` in `src/config.py`).
    - Because Milestone 2 uses `InMemorySaver` and `InMemoryStore`, all thread
      history and saved preferences live only in RAM while this script runs and
      reset as soon as the script exits.
"""

import json
import os
from typing import Any

# `load_dotenv()` reads key/value pairs from the local `.env` file into
# `os.environ` (environment variables). It lives here in the entry script
# instead of inside `src/agent.py` so importing `src/` never triggers side effects.
from dotenv import load_dotenv

# Layer 1 message classes from `langchain-core`:
# - HumanMessage represents the user's input turn.
# - ToolMessage represents the output returned by a tool back into the agent loop.
from langchain_core.messages import HumanMessage, ToolMessage

from src.agent import build_sql_agent
from src.schemas import AnalysisPlan, RequestContext, SQLAnswer

from langchain.agents.structured_output import ProviderStrategy


def extract_final_text(result: dict[str, Any]) -> str:
    """
    Pull the final assistant reply out of an `agent.invoke(...)` result dict as plain text.

    Why this helper exists:
        - `result["messages"]` holds the full list of messages for the thread
          (older messages, user inputs, AI tool-call requests, tool outputs, and
          finally the AI's written answer).
        - Some LLM providers return `.content` as a simple `str`, while others
          (or multimodal/structured responses) return a `list` of content blocks
          such as `[{"type": "text", "text": "Hello"}]`. This helper normalizes
          both shapes into one printable string.
    """
    # `[-1]` is Python negative indexing: it grabs the last item in the list.
    # Guarding against an empty list avoids an `IndexError` if a response ever came back empty.
    messages = result.get("messages", [])
    if not messages:
        return ""

    content = messages[-1].content

    # Fast path: most standard text replies from ChatOpenAI arrive as a plain string.
    if isinstance(content, str):
        return content

    # List path: iterate over each block in `content` and pull out its text.
    # This list comprehension loops over `block` in `content`:
    # - If `block` is a dict, `block.get("text", "")` reads its "text" field
    #   (defaulting to "" if missing instead of crashing with KeyError).
    # - Otherwise, convert `block` to a string with `str(block)`.
    # Then `"".join(parts)` stitches all text pieces into one continuous string.
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts)

    # Fallback for any unexpected non-str, non-list payload.
    return str(content)


def latest_turn_tool_messages(messages: list[Any]) -> list[ToolMessage]:
    """
    Return only the `ToolMessage` objects produced during the MOST RECENT user turn.

    Why this helper exists:
        When a checkpointer (`InMemorySaver`) is attached, `agent.invoke(...)`
        returns the ENTIRE conversation history for that `thread_id` in
        `result["messages"]`, not just the new turn. Without filtering, Call 2
        would look like it re-ran Call 1's tools.
    """
    # Start at -1 so if no HumanMessage were found, slicing at `last_human_idx + 1`
    # starts cleanly at index 0 (the beginning of the list).
    last_human_idx = -1

    # `enumerate(messages)` yields pairs of (index, message) while looping.
    # Every time we see a HumanMessage, we overwrite `last_human_idx`, so when
    # the loop finishes, it holds the position of the final user prompt.
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    # `messages[last_human_idx + 1 :]` slices everything strictly AFTER that last
    # user message (i.e., only the current turn's AI replies and tool results).
    # The comprehension keeps only items that are `ToolMessage` instances.
    return [
        msg for msg in messages[last_human_idx + 1 :] if isinstance(msg, ToolMessage)
    ]


def print_header(title: str) -> None:
    """Print a clear visual divider banner in the terminal before each trace call."""
    # `"=" * 72` repeats the `=` character 72 times to create a horizontal separator line.
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def print_turn_summary(agent: Any, config: dict[str, Any], result: dict[str, Any]) -> None:
    """
    Print a compact diagnostic summary for one agent turn:
      1. Which tools ran during THIS turn (in order).
      2. The assistant's final natural-language answer.
      3. What `current_plan` value is currently saved inside the checkpointer state.
    """
    tool_msgs = latest_turn_tool_messages(result["messages"])
    # List comprehension extracting each ToolMessage's `.name` attribute
    # (e.g., `["save_user_preference", "get_database_schema", "run_sql_query"]`).
    print("Tools used:", [tm.name for tm in tool_msgs])
    print("Answer:\n", extract_final_text(result))

    # `agent.get_state(config)` asks the checkpointer (`InMemorySaver`) for the
    # latest saved snapshot belonging to `config["configurable"]["thread_id"]`.
    # `.values` is a plain dict matching `SQLAgentState` (`messages`, optional `current_plan`).
    # Using `.get("current_plan")` safely returns `None` if no plan was saved on that
    # thread yet, instead of crashing with a `KeyError`.
    saved_plan = agent.get_state(config).values.get("current_plan")
    # `type(saved_plan).__name__` confirms whether InMemorySaver preserved the
    # Pydantic class (`AnalysisPlan`) or downgraded it to `dict` / `NoneType`.
    print(f"State current_plan ({type(saved_plan).__name__}): {saved_plan}")


def main() -> None:
    """Run all 6 Milestone 2 verification calls sequentially from the command line."""
    # Load `.env` variables into this Python process.
    load_dotenv()

    # Fail fast with a clear message if the API key is missing.
    # We only check truthiness (present & non-empty) and NEVER print the secret value.
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Set it in your local .env file.")

    # Build ONE shared agent instance for Calls 1–5 so all 5 calls share the same
    # in-memory `checkpointer` (thread snapshots) and `store` (user preferences).
    # If we rebuilt the agent between calls, RAM-backed memory would start blank.
    agent = build_sql_agent()

    # -------------------------------------------------------------------------
    # CALL 1: User "alice" on thread "chat_1"
    # Purpose:
    #   - Save a lasting user preference into `store` under ("users", "alice").
    #   - Seed `current_plan` with a Pydantic `AnalysisPlan` object to test
    #     whether `InMemorySaver` stores and reloads it cleanly.
    #   - Execute a multi-table SQL join query so Call 2 has something to refer back to.
    # -------------------------------------------------------------------------
    print_header("CALL 1 | user='alice' | thread_id='chat_1' (Save pref + plan + query)")

    # LangChain separates invocation inputs into 3 distinct slots:
    #   1. `input`   (1st positional arg): mutable thread state updates for this turn
    #                                      (`messages` and optional custom state fields).
    #   2. `config`  (keyword arg): routing/execution metadata; `thread_id` tells
    #                               `InMemorySaver` which conversation thread to load/save.
    #   3. `context` (keyword arg): immutable per-run caller metadata matching
    #                               `RequestContext`, injected into `ToolRuntime.context`
    #                               inside tools without appearing in LLM messages.
    cfg_chat_1 = {"configurable": {"thread_id": "chat_1"}}
    ctx_alice_1 = RequestContext(user_id="alice", session_id="chat_1")

    # Build a sample `AnalysisPlan` manually here (Milestone 3 will automate this
    # using `@before_agent` middleware).
    initial_plan = AnalysisPlan(
        goal="Save Alice's reporting preference and identify the top region by completed revenue.",
        steps=[
            "Save Alice's preference to exclude cancelled orders and report revenue in USD.",
            "Inspect the database schema.",
            "Query completed revenue grouped by customer region and report the top region.",
        ],
    )

    res_1 = agent.invoke(
        {
            # Notice we only send the NEW HumanMessage; the checkpointer keeps older ones.
            "messages": [
                HumanMessage(
                    content=(
                        "Remember for future queries: always exclude cancelled orders and report "
                        "revenue in USD. Now tell me which region has the highest completed revenue "
                        "(show the breakdown for all regions)."
                    )
                )
            ],
            "current_plan": initial_plan,
        },
        config=cfg_chat_1,
        context=ctx_alice_1,
    )
    print_turn_summary(agent, cfg_chat_1, res_1)

    # -------------------------------------------------------------------------
    # CALL 2: User "alice" on the SAME thread "chat_1"
    # Purpose:
    #   - Prove short-term thread continuity: we do NOT pass Call 1's messages
    #     or `current_plan` again, yet the agent should recall the regional breakdown
    #     and `State current_plan` should still hold Call 1's `AnalysisPlan`.
    # -------------------------------------------------------------------------
    print_header("CALL 2 | user='alice' | thread_id='chat_1' (Follow-up continuity)")
    res_2 = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="What was the second-highest region from our previous result?"
                )
            ]
        },
        config=cfg_chat_1,  # Same thread_id => reloads Call 1's messages & state.
        context=ctx_alice_1,
    )
    print_turn_summary(agent, cfg_chat_1, res_2)

    # -------------------------------------------------------------------------
    # CALL 3: User "alice" on a NEW thread "chat_2"
    # Purpose:
    #   - Prove short-term thread isolation vs. long-term user persistence:
    #     * Because `thread_id` is new ("chat_2"), the agent should NOT remember
    #       Call 1's region question (`current_plan` should also be `None`).
    #     * Because `user_id` is still "alice", calling `get_user_preferences`
    #       should still retrieve "exclude cancelled orders" / "USD" from `store`.
    # -------------------------------------------------------------------------
    print_header("CALL 3 | user='alice' | thread_id='chat_2' (New thread, same user store)")
    cfg_chat_2 = {"configurable": {"thread_id": "chat_2"}}
    ctx_alice_2 = RequestContext(user_id="alice", session_id="chat_2")
    res_3 = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "First: do you remember what region question we discussed earlier? "
                        "Second: check my saved preferences and tell me what rules apply to my queries."
                    )
                )
            ]
        },
        config=cfg_chat_2,
        context=ctx_alice_2,
    )
    print_turn_summary(agent, cfg_chat_2, res_3)

    # -------------------------------------------------------------------------
    # CALL 4: User "bob" on a NEW thread "chat_3"
    # Purpose:
    #   - Prove strict user isolation: Bob has a different `user_id` ("bob") and
    #     `thread_id` ("chat_3"), so he should see neither Alice's chat history
    #     nor Alice's `("users", "alice")` store namespace.
    # -------------------------------------------------------------------------
    print_header("CALL 4 | user='bob' | thread_id='chat_3' (User isolation)")
    cfg_chat_3 = {"configurable": {"thread_id": "chat_3"}}
    ctx_bob = RequestContext(user_id="bob", session_id="chat_3")
    res_4 = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Do you remember any prior question from another chat? "
                        "Also check my saved preferences and tell me if I have any rules saved."
                    )
                )
            ]
        },
        config=cfg_chat_3,
        context=ctx_bob,
    )
    print_turn_summary(agent, cfg_chat_3, res_4)

    # -------------------------------------------------------------------------
    # CALL 5: User "alice" on "chat_4" with `max_sql_rows=3`
    # Purpose:
    #   - Prove that `RequestContext.max_sql_rows` actually reaches `run_sql_query`
    #     via `runtime.context.max_sql_rows` and caps the DB fetch at 3 rows
    #     (setting `truncated=True`, because `orders` has 240 rows).
    # -------------------------------------------------------------------------
    print_header("CALL 5 | user='alice' | thread_id='chat_4' (max_sql_rows=3)")
    cfg_chat_4 = {"configurable": {"thread_id": "chat_4"}}
    ctx_limited = RequestContext(user_id="alice", session_id="chat_4", max_sql_rows=3)
    res_5 = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Run this exact query with run_sql_query: "
                        "`SELECT order_id, order_date, status FROM orders ORDER BY order_id` "
                        "and report how many rows were returned and whether it was truncated."
                    )
                )
            ]
        },
        config=cfg_chat_4,
        context=ctx_limited,
    )
    print_turn_summary(agent, cfg_chat_4, res_5)

    # Double-check the raw JSON returned by `run_sql_query` itself (not just what
    # the LLM claimed in prose) so we verify the tool output directly.
    for tm in latest_turn_tool_messages(res_5["messages"]):
        if tm.name == "run_sql_query":
            if isinstance(tm.content, str):
                try:
                    payload = json.loads(tm.content)
                    print(
                        "Tool payload check -> row_count:",
                        payload.get("row_count"),
                        "| truncated:",
                        payload.get("truncated"),
                    )
                except json.JSONDecodeError:
                    print("Tool payload was not valid JSON:", tm.content)
            else:
                print("Tool payload was non-string content:", tm.content)

    # -------------------------------------------------------------------------
    # CALL 6: Separate agent with `response_format=SQLAnswer`
    # Purpose:
    #   - Prove LangChain's structured-output slot on `create_agent` returns a
    #     validated Pydantic `SQLAnswer` instance at `result["structured_response"]`.
    #   - Note: calling `build_sql_agent(...)` without passing `checkpointer`/`store`
    #     creates fresh empty memory slots for this second agent, which is why the
    #     prompt explicitly specifies "completed orders only" instead of relying on
    #     Alice's saved preference from Call 1.
    # -------------------------------------------------------------------------
    print_header("CALL 6 | structured_response with response_format=SQLAnswer")
    structured_agent = build_sql_agent(
            response_format=ProviderStrategy(SQLAnswer, strict=True)
        )
    cfg_struct = {"configurable": {"thread_id": "structured_1"}}
    res_6 = structured_agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Using order_items.line_total_usd, give me the total revenue in USD "
                        "and total order count for completed orders only."
                    )
                )
            ]
        },
        config=cfg_struct,
        context=RequestContext(user_id="alice", session_id="structured_1"),
    )

    # `.get("structured_response")` reads the parsed output attached by `create_agent`
    # when `response_format` is set.
    sr = res_6.get("structured_response")
    print("type:", type(sr).__name__, "| isinstance SQLAnswer:", isinstance(sr, SQLAnswer))

    # Pydantic v2's `.model_dump()` converts a `BaseModel` instance into a plain
    # Python dict so it prints cleanly (and serializes easily to JSON later).
    print(sr.model_dump() if isinstance(sr, SQLAnswer) else sr)


# Standard Python entry-point guard:
# Code inside this block runs ONLY when executed directly (`python -m scripts.demo_cli`).
# If another script or test ever imports `extract_final_text` from this file,
# `main()` will NOT run automatically (so no accidental API calls happen on import).
if __name__ == "__main__":
    main()