from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "analytics.db"
MODEL_ID = "openai=gpt-4o-mini"
MAX_SQL_ROWS = 100
MODEL_CALL_LIMIT = 12