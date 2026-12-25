"""Database engines."""

from sqlalchemy import URL, Engine, create_engine

from app.config import Settings


def _create_readonly(url: URL) -> Engine:
    return create_engine(
        url,
        connect_args={"connect_timeout": 5},
        execution_options={"postgresql_readonly": True},
        pool_pre_ping=True,
    )


def create_readonly_engine(settings: Settings) -> Engine:
    """Engine for the agent's tools: a SELECT-only role without access to personal data."""
    return _create_readonly(settings.readonly_database_url)


def create_personal_engine(settings: Settings) -> Engine:
    """Engine for a query on personal data that the user has approved. Never give it to a tool."""
    return _create_readonly(settings.personal_database_url)
