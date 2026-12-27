"""Environment-driven settings.  No secrets in source; see .env.example."""
import os


def _csv(k, d=""):
    return [x.strip().rstrip("/") for x in os.getenv(k, d).split(",") if x.strip()]


ALLOWED_ORIGINS = _csv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080")
DB_PATH = os.getenv("DB_PATH", "data/runs.sqlite3")
# API_KEYS="viewer:KEY1,operator:KEY2,engineer:KEY3".  Empty = open demonstration mode.
API_KEYS = {k: r for r, k in (x.split(":", 1) for x in _csv("API_KEYS"))}
RATE_PER_MIN = int(os.getenv("RATE_PER_MIN", "240"))
MAX_BODY = int(os.getenv("MAX_BODY_BYTES", "262144"))
JOB_WORKERS = int(os.getenv("JOB_WORKERS", "1"))
HISTORIAN_ENABLED = os.getenv("HISTORIAN_ENABLED", "false").lower() == "true"
ENABLED_MODES = ["simulation", "replay"] + (["shadow"] if HISTORIAN_ENABLED else [])
