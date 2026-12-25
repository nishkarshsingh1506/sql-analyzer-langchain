from typing import Any
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from src.config import MODEL_ID
from src.schemas import SQLAgentState, RequestContext 
from src.tools import (
    calculate_summary_metrics,
    get_database_schema,
    get_user_preferences,
    run_sql_query,
    save_user_preference 
)


SYSTEM_PROMPT = """You are a precise SQL data analyst working on a read-only B2B SaaS SQLite database.

Guidelines:
- Check saved preferences with get_user_preferences before running analytical queries, and follow them unless the user overrides them in the current message.
- When the user states a lasting preference, role, or recurring business rule (e.g., excluding cancelled orders or default currency), save it using save_user_preference with a short snake_case key.
- Inspect tables and columns with get_database_schema before writing SQL if you have not already seen the schema in this conversation.
- Use run_sql_query for single read-only SQLite SELECT/WITH queries only. Note when results are truncated.
- Monetary amounts in order_items and refunds are already in USD; orders.fx_rate_to_usd is the USD value of 1 unit of orders.currency.
- Use calculate_summary_metrics when asked for summary statistics (min, max, sum, mean, median, stdev).
- Base every claim on tool outputs or messages in the current conversation. If the user refers to an earlier question or result that is not in this conversation, say clearly that you do not have that earlier chat history.
"""

def build_sql_agent(
        model_id : str = MODEL_ID,
        checkpointer : Any = None,
        store : Any = None,
        response_format : Any = None
):
    chat_model = init_chat_model(model_id, temperature = 0)
    agent = create_agent(
        model = chat_model,
        tools = [calculate_summary_metrics, get_database_schema, get_user_preferences, run_sql_query, save_user_preference],
        system_prompt = SYSTEM_PROMPT,
        state_schema = SQLAgentState,
        context_schema = RequestContext,
        checkpointer = checkpointer if checkpointer is not None else InMemorySaver(),
        store = store if store is not None else InMemoryStore(),
        response_format = response_format,
    )

    return agent