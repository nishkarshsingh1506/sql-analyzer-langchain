sql_analyzer_lc/
├── .env                        # Local secret API keys (NEVER commit to Git)
├── .env.example                # Safe template showing which env vars are needed
├── .gitignore                  # Tells Git which files/folders to ignore
├── README.md                   # Short setup & run guide for your future self
├── requirements.txt            # List of Python packages this project needs
├── data/
│   ├── seed_db.py              # Script that creates & fills analytics.db
│   ├── analytics.db            # Generated SQLite DB (created by seed_db.py; gitignored)
│   ├── business_glossary.md    # Plain-English metric definitions (used in Milestone 5)
│   └── chroma_db/              # Generated vector index (created in Milestone 5; gitignored)
├── src/
│   ├── __init__.py             # Marks src/ as a Python package so imports work cleanly
│   ├── config.py               # Central settings: model ID, DB paths, loop limits
│   ├── schemas.py              # Data blueprints: Pydantic models, SQLAgentState, RequestContext
│   ├── db.py                   # Read-only SQLite connection helper (safe per-call connections)
│   ├── tools.py                # LangChain @tool functions the agent can invoke
│   ├── rag.py                  # Milestone 5: loader, splitter, Chroma retriever setup
│   ├── middleware.py           # Milestone 3: custom & prebuilt middleware stack
│   ├── agent.py                # Milestone 2+: wires init_chat_model + create_agent + slots
│   ├── sse.py                  # Milestone 4: converts astream() events into SSE frames
│   └── api.py                  # Milestone 4: FastAPI routes, lifespan startup/shutdown
├── scripts/
│   └── demo_cli.py             # Throwaway/manual runner scripts for Milestones 2–3
├── mcp_server/
│   └── sql_mcp_server.py       # Milestone 6 (optional): standalone FastMCP stdio server
└── tests/
    ├── __init__.py             # Lets pytest discover test imports cleanly
    ├── test_tools.py           # Milestone 1: fast tests with zero LLM calls
    └── test_agent_smoke.py     # Milestone 2+: multi-turn, memory, and safety checks