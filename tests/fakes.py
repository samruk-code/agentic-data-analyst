"""A chat model that follows a script, so that agent tests need no API key."""

import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field
from sqlalchemy import Engine

from app.config import Settings
from tools import sandbox
from tools.registry import build_tools
from tools.schema_index import Found
from tools.store import ResultStore

Reply = AIMessage | Exception | Callable[[list[BaseMessage]], AIMessage]


def calls(*requests: tuple[str, dict[str, Any]]) -> AIMessage:
    """A model reply that asks for one or more tool calls."""
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": uuid4().hex} for name, args in requests],
    )


def sql(query: str) -> AIMessage:
    return calls(("sql_query_runner", {"query": query}))


def intent(kind: str = "new_query", question: str = "", **details: Any) -> AIMessage:
    """What the small model returns for a question."""
    return calls(("Intent", {"kind": kind, "standalone_question": question, **details}))


class SmallModel(BaseChatModel):
    """Calls every message a new question and writes short summaries, unless given a script."""

    script: list[Any] = Field(default_factory=list)
    seen: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "small"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "SmallModel":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        text = messages[-1].text
        self.seen.append(text)
        if text.startswith("Summarize"):
            reply = AIMessage("A SUMMARY")
        else:
            reply = self.script.pop(0) if self.script else intent()
        if isinstance(reply, BaseException):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


class ScriptedModel(BaseChatModel):
    script: list[Any]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(messages)
        reply = self.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if not isinstance(reply, AIMessage):
            reply = reply(messages)
        # Real replies have unique IDs. LangGraph replaces a message when an ID comes back.
        reply = reply.model_copy(update={"id": uuid4().hex})
        return ChatResult(generations=[ChatGeneration(message=reply)])


class FakeRetriever:
    """Schema search without the models: always finds the given tables."""

    def __init__(self, *names: str, indexed_at: datetime | None = None) -> None:
        self.names = names or ("orders", "order_items", "products", "customers", "regions")
        self.indexed_at = indexed_at or datetime.now(UTC)

    def search(self, question: str, k: int) -> Found:
        return Found(list(self.names[:k]), self.indexed_at)


class LocalWorker(sandbox._Worker):
    def _stop_container(self) -> None:
        with suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)


class UnsafeLocalSandbox(sandbox.Sandbox):
    """Runs the child process without a container, for tests that need no isolation."""

    worker = LocalWorker

    def command(self, name: str) -> list[str]:
        child = Path(sandbox.__file__).with_name("_python_child.py")
        return ["env", "-i", "MPLBACKEND=Agg", sys.executable, "-I", "-X", "utf8", str(child)]

    def warm(self) -> None:
        pass


def make_tools(store: ResultStore, engine: Engine, settings: Settings) -> list[BaseTool]:
    return build_tools(store, engine, settings, FakeRetriever(), UnsafeLocalSandbox())
