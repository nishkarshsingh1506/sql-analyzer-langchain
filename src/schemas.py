from langchain.agents import AgentState
from typing import Annotated, NotRequired
from pydantic import Field, BaseModel, ConfigDict
from src.config import MAX_SQL_ROWS


## Context is a read-only object that carries per-request caller info like user id, session id and roles and per-call flags. The shape of context is provided to create_agent(..., context_schema=RequestContext) through context_schema paramter of the call. For that, the user must create a class using @dataclass or by subclassing the Pydantic BaseModel.
class RequestContext(BaseModel):
    """Immutable per-run metadata passed via create_agent(context_schema=...)."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    user_id : Annotated[str, Field(description= "User Id")]
    session_id : Annotated[str | None, Field(description= "Session Id", default = None)]
    include_plan : Annotated[bool, Field(description= "Include plan or not?", default = True)]
    max_sql_rows : Annotated[int , Field(description= "Maximum number of rows to fetch.", ge=1, le=500, default = MAX_SQL_ROWS)]


class PreferenceItem(BaseModel):
    """This is custom data type, exactly like a dictionary, with key value pair.  But since this class subclasses BaseModel from pydantic the contents are accessed using pref.key and pref.value"""
    model_config = ConfigDict(extra="forbid")
    key : Annotated[str, Field(description= "Short snake_case category name, e.g., 'user_role', 'default_region', 'excluded_order_status', 'currency_format'.")]
    value : Annotated[str, Field(description= "Concise factual rule or preference stated by the user.")]

class LTMemoryExtractionResult(BaseModel):
    """List of Preference Item - This is how the LLM should return the result once it has extracted any new preference it has discovered in last human message"""
    model_config = ConfigDict(extra="forbid")
    preferences : Annotated[list[PreferenceItem], Field(description= "Lasting user preferences, roles, or business rules found in the message. Empty list if none.", default_factory= list)]


class AnalysisPlan(BaseModel):
    """Schema for how the LLM should generate the plan"""
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(description="One-sentence summary of what the user wants answered.")
    steps: list[str] = Field(
        min_length=1,
        description="Ordered, concise steps to answer the request using available tools.",
    )

class SQLAnswer(BaseModel):
    """Schema for how the LLM should produce the final response, backed with all queries executed to arrive at answer and any assumptions/caveats"""
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(description="Clear analytical answer grounded in tool results.")
    sql_queries: list[str] = Field(
        default_factory=list,
        description="SQL queries executed to support the answer.",
    )
    caveats: list[str] = Field(
        default_factory=list,
        description="Data limits, truncations, filters, or assumptions applied.",
    )

## The agent state is a typed dictionary which the agent or llm tracks/sees/uses (mainly messages) to generate responses. By default agent state is a TypedDict. By default, the TypedDict agent state has only 1 field - messages. If a user wants llm to track more custom field then a new class must be created by user which subclasses AgentState. The user can add more fields there. And finally, this new class must be passed to state_schema parameter of the create_agent(..., state_schema=SQLAgentState), which tells LangChain runtime to use this schema to create agent state. Also, this same schema is used by checkpointer to take snapshot of agent state to store in memory.
class SQLAgentState(AgentState):
    """Per-thread agent state - the snapshot of which the checkpointer saves"""
    current_plan : NotRequired[AnalysisPlan]
