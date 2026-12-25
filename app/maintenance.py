"""Deletes expired results and idle sessions: uv run python -m app.maintenance

The chat also does this when it starts. Schedule this command only if it runs rarely.
"""

import sys

from psycopg_pool import PoolTimeout

from agent.checkpoints import SessionStore, open_sessions
from app.config import Settings, get_settings
from tools.store import ResultStore


def create_store(settings: Settings) -> ResultStore:
    return ResultStore(settings.artifact_dir, ttl_s=settings.artifact_ttl_hours * 3600)


def clean_up(
    settings: Settings, sessions: SessionStore, store: ResultStore, keep: str | None = None
) -> int:
    """Delete what is past its retention period, except the session keep. Returns how many."""
    store.clean_up(settings.session_retention_days * 24 * 3600)
    return sessions.delete_idle(settings.session_retention_days, keep=keep)


def main() -> int:
    settings = get_settings()
    try:
        with open_sessions(settings) as sessions:
            deleted = clean_up(settings, sessions, create_store(settings))
    except PoolTimeout:
        print("Postgres is not reachable.", file=sys.stderr)
        return 1
    print(f"Deleted {deleted} idle sessions and all expired results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
