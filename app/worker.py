"""Answers the questions of the web app: uv run python -m app.worker

Each process answers one question at a time. Start more of them to answer several.
"""

import logging
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from redis import Redis
from redis.exceptions import RedisError
from rq import SimpleWorker
from rq.serializers import JSONSerializer
from sqlalchemy import Engine

from agent.audit import AuditLog, PostgresAuditLog
from agent.checkpoints import SessionStore, open_sessions
from agent.core import build_agent
from agent.llm import ConfigurationError, create_model
from agent.middleware import is_transient
from agent.review import Review
from agent.session import (
    Answer,
    ChatSession,
    Event,
    FigureReady,
    Notice,
    Opening,
    Partial,
    ToolFinished,
    ToolRequested,
)
from agent.tracing import configure_tracing
from app.accounts import Accounts, User
from app.cli import open_sandbox, refresh_index
from app.config import Settings, get_settings
from app.db import create_personal_engine, create_readonly_engine
from app.folders import result_store, upload_folder
from app.jobs import FINAL, JobChannel, connect, open_queue
from tools.envelope import ToolResult
from tools.sandbox import Sandbox
from tools.schema_index import SchemaRetriever, open_schema_index

logger = logging.getLogger(__name__)

UNAVAILABLE = "The language model is not available right now. Please try again in a minute."
FAILED = "Something went wrong while answering. Please try again."
TOO_LONG = "The analysis took too long and was stopped. Try a narrower question."
LANGUAGES = {"query": "sql", "code": "python"}


class Cancelled(Exception):
    pass


class OutOfTime(Exception):
    pass


@dataclass
class Services:
    """What a worker opens once and uses for every question."""

    settings: Settings
    model: BaseChatModel
    small_model: BaseChatModel
    sessions: SessionStore
    accounts: Accounts
    redis: Redis
    audit: AuditLog
    engine: Engine
    personal_engine: Engine
    retriever: SchemaRetriever
    sandbox: Sandbox | None

    def open_chat(self, user: User, session_id: str, approve: Any) -> ChatSession:
        """The agent for one user: their tools, their files, their results."""
        settings = self.settings.model_copy(
            update={"upload_dir": upload_folder(self.settings, user)}
        )
        store = result_store(self.settings, user)
        agent = build_agent(
            self.model,
            small_model=self.small_model,
            checkpointer=self.sessions.saver,
            store=store,
            engine=self.engine,
            settings=settings,
            retriever=self.retriever,
            as_of=date.today(),
            audit=self.audit,
            sandbox=self.sandbox,
            personal_engine=self.personal_engine if user.approve_personal else None,
            sources=user.sources,
        )
        return ChatSession(
            agent,
            store=store,
            model_name=settings.llm_model,
            approve=approve,
            audit=self.audit,
            settings=settings,
            session_id=session_id,
            stream_text=True,
        )


def describe_step(name: str, result: ToolResult) -> dict[str, Any]:
    """A step without its rows. The user can load those by result_id for as long as they exist."""
    data = result.data or {}
    nested = data.get("result")
    stored = data if "result_id" in data else nested if isinstance(nested, dict) else {}
    key = next((key for key in LANGUAGES if key in result.input), None)
    return {
        "tool": name,
        "ok": result.success,
        "language": LANGUAGES.get(key or ""),
        "code": result.input.get(key) if key else None,
        "subject": result.input.get("filename") or result.input.get("title"),
        "result_id": stored.get("result_id"),
        "row_count": stored.get("row_count"),
        "error": result.error_message,
    }


def _publish(channel: JobChannel, event: Event, turn: dict[str, Any]) -> None:
    """Show an event to the user, and keep what belongs to the history."""
    match event:
        case Opening(text):
            channel.publish("opening", text=text)
        case ToolRequested(name):
            channel.publish("tool", tool=name)
        case ToolFinished(name, result):
            turn["steps"].append(describe_step(name, result))
            channel.publish("step", **turn["steps"][-1])
        case Partial(text):
            channel.publish("partial", text=text)
        case FigureReady(title=title, image_id=image_id):
            turn["figures"].append({"title": title, "image_id": image_id})
            channel.publish("figure", **turn["figures"][-1])
        case Notice(text):
            channel.publish("notice", text=text)
        case Answer(text):
            turn["answer"] = text


def answer_question(services: Services, job_id: str) -> None:
    accounts, settings = services.accounts, services.settings
    channel = JobChannel(services.redis, job_id)
    row = accounts.turn(job_id)
    user = accounts.user(row["user_id"]) if row else None
    if row is None or user is None:
        return  # Deleted while it was waiting.
    turn: dict[str, Any] = {"steps": [], "figures": [], "answer": None}
    deadline = time.monotonic() + settings.turn_timeout_s
    status, error = "failed", None

    def approve(review: Review) -> bool:
        return channel.ask(uuid4().hex, vars(review), settings.review_timeout_s)

    with channel.keep_alive():
        if not accounts.start(job_id):
            return
        try:
            channel.publish("started")
            chat = services.open_chat(user, row["session_id"], approve)
            for event in chat.ask(row["question"]):
                _publish(channel, event, turn)
                if channel.cancelled:
                    raise Cancelled
                if time.monotonic() > deadline:
                    raise OutOfTime
            status = "finished"
        except Cancelled:
            status, turn["answer"] = "cancelled", None
        except OutOfTime:
            error = TOO_LONG
        except Exception as failure:
            logger.exception("Question %s failed", job_id)
            error = UNAVAILABLE if is_transient(failure) else FAILED
        accounts.finish(job_id, status, error=error, **turn)
        channel.publish(FINAL, status=status, answer=turn["answer"], error=error)


_services: Services | None = None


def run_job(job_id: str) -> None:
    """What the queue calls."""
    if _services is None:
        raise RuntimeError("Start the worker with: uv run python -m app.worker")
    answer_question(_services, job_id)


def forget(session_id: str) -> None:
    """Delete what the agent saved about a conversation."""
    if _services is None:
        raise RuntimeError("Start the worker with: uv run python -m app.worker")
    _services.sessions.saver.delete_thread(session_id)


def clean_up(settings: Settings, sessions: SessionStore, accounts: Accounts) -> None:
    sessions.delete_idle(settings.session_retention_days)
    accounts.delete_idle(settings.session_retention_days)
    for user in accounts.users():
        result_store(settings, user).clean_up(settings.session_retention_days * 24 * 3600)


def main() -> int:
    # Under its full name, so that the queue finds the services that are set here.
    import app.worker as this

    settings = get_settings()
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(settings.output_dir) / "worker.log"),
        ],
    )
    sandbox = tracing = None
    try:
        model = create_model(settings)
        small_model = create_model(settings, settings.small_model)
        redis = connect(settings)
        redis.ping()
        audit = PostgresAuditLog(settings)
        tracing = configure_tracing(settings, audit)
        engine, personal_engine = create_readonly_engine(settings), create_personal_engine(settings)
        accounts = Accounts(settings)
        with open_sessions(settings) as sessions, open_schema_index(settings) as index:
            clean_up(settings, sessions, accounts)
            refresh_index(index, engine)
            sandbox = open_sandbox()
            this._services = Services(
                settings=settings,
                model=model,
                small_model=small_model,
                sessions=sessions,
                accounts=accounts,
                redis=redis,
                audit=audit,
                engine=engine,
                personal_engine=personal_engine,
                retriever=index,
                sandbox=sandbox,
            )
            # In this process, not in a fork per job: the search model and the warm sandbox are
            # expensive to start.
            worker = SimpleWorker([open_queue(redis)], connection=redis, serializer=JSONSerializer)
            worker.work()
            return 0
    except ConfigurationError as error:
        print(error, file=sys.stderr)
    except (RedisError, OSError) as error:
        print(f"Is docker compose running? {error}", file=sys.stderr)
    finally:
        if sandbox:
            sandbox.close()
        if tracing:
            tracing.flush()
    return 2


if __name__ == "__main__":
    sys.exit(main())
