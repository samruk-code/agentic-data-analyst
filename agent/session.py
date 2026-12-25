"""A conversation with the agent, independent of how it is displayed."""

import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from agent.audit import AuditLog, ModelCallRecorder
from agent.guards import HIDDEN_CELLS, SessionLimits, remove_images
from agent.memory import WorkingMemory
from agent.prompts import PROMPT_VERSION
from agent.review import Review
from agent.tracing import TurnTrace
from agent.turns import turn_starts
from app.config import Settings
from tools.envelope import ToolResult
from tools.privacy import scrub
from tools.store import ResultStore

logger = logging.getLogger(__name__)


@dataclass
class ToolRequested:
    name: str


@dataclass
class ToolFinished:
    name: str
    result: ToolResult


@dataclass
class Opening:
    """What the agent is about to look at. Shown before the first step, not part of the answer."""

    text: str


@dataclass
class Partial:
    """The answer so far. A later one replaces it, and the Answer replaces them all."""

    text: str


@dataclass
class FigureReady:
    title: str
    png: bytes = field(repr=False)
    image_id: str = ""


@dataclass
class Answer:
    text: str


@dataclass
class Notice:
    """Something the user should know that is not part of the answer."""

    text: str


Event = Opening | ToolRequested | ToolFinished | Partial | FigureReady | Notice | Answer

# The step that reads the question, before the first call of the main model.
READ_QUESTION = f"{WorkingMemory.__name__}.before_agent"
# Ends of lines and sentences.
_PAUSE = re.compile(r"\n|(?<=[.!?:])\s")


class Draft:
    """Collects the answer while the model writes it, and shows it one sentence at a time.

    Whole sentences only, so that an email address or phone number is never shown in halves that
    the cleaning would not recognize.
    """

    def __init__(self) -> None:
        self._id: str | None = None
        self._text = ""
        self._shown = 0

    def add(self, chunk: AIMessageChunk) -> Partial | None:
        if chunk.id != self._id:  # Another model call, or a second attempt.
            self._id, self._text, self._shown = chunk.id, "", 0
        self._text += chunk.text
        ends = [match.end() for match in _PAUSE.finditer(self._text)]
        if not ends or ends[-1] <= self._shown:
            return None
        self._shown = ends[-1]
        return Partial(scrub(remove_images(self._text[: self._shown])))


class ChatSession:
    """One saved conversation. Its session_id is the thread_id of its checkpoints.

    A failed or cancelled turn stays saved until the next question, so it can be continued.
    Asking something else drops it, and leaves no trace of it in the history.
    """

    def __init__(
        self,
        agent: CompiledStateGraph,
        *,
        store: ResultStore,
        model_name: str,
        approve: Callable[[Review], bool],
        audit: AuditLog,
        settings: Settings,
        session_id: str | None = None,
        prompt_version: str = PROMPT_VERSION,
        stream_text: bool = False,
    ) -> None:
        """approve shows a review to the user and returns whether they said yes.

        With stream_text, the answer also arrives in parts, as Partial events.
        """
        self._modes = ["updates", "messages"] if stream_text else ["updates"]
        self._agent = agent
        self._store = store
        self._model_name = model_name
        self._approve = approve
        self._audit = audit
        self._prompt_version = prompt_version
        self._limits = SessionLimits(audit, settings)
        self.reset(session_id)

    def reset(self, session_id: str | None = None) -> None:
        """Switch to a saved session, or start a new one."""
        if session_id:
            self._audit.open_session(session_id)
        self.session_id = session_id or str(uuid4())
        self.trace = TurnTrace()

    @property
    def history(self) -> list[AnyMessage]:
        return self._agent.get_state(self._thread).values.get("messages", [])

    @property
    def context_tokens(self) -> dict[str, int]:
        """Estimated size of each layer of the latest model call."""
        return self._agent.get_state(self._thread).values.get("context_tokens", {})

    @property
    def unfinished_question(self) -> str | None:
        """The question of a turn that broke off, or None if the last turn finished."""
        state = self._agent.get_state(self._thread)
        messages = state.values.get("messages", [])
        starts = turn_starts(messages)
        return messages[starts[-1]].text if state.next and starts else None

    def ask(self, question: str) -> Iterator[Event]:
        self._audit.record(self.session_id, "question", output=question)
        return self._run({"messages": [HumanMessage(question)]}, self._last_good_checkpoint())

    def resume(self) -> Iterator[Event]:
        """Continue a turn that broke off. Steps that had finished are not run again."""
        if self.unfinished_question is None:
            raise ValueError("There is no unfinished turn.")
        self._audit.record(self.session_id, "resumed")
        return self._run(None, self._thread)

    @property
    def _thread(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.session_id}}

    def _last_good_checkpoint(self) -> dict[str, Any]:
        """Where the next question starts from.

        A broken-off turn may end between a tool call and its result, which providers reject.
        Starting from the checkpoint before it makes a new branch of the same thread.
        """
        if not self._agent.get_state(self._thread).next:
            return self._thread
        for state in self._agent.get_state_history(self._thread):
            if not state.next:
                return state.config
        self._agent.checkpointer.delete_thread(self.session_id)  # The first turn broke off.
        return self._thread

    def _run(self, step: dict | Command | None, start: dict[str, Any]) -> Iterator[Event]:
        self.trace = TurnTrace()
        draft = Draft()
        options = {
            "callbacks": [self.trace, ModelCallRecorder(self._audit, self.session_id)],
            "run_name": "data-analysis-agent",
            "tags": [self._prompt_version, self._model_name],
            "metadata": {
                "session_id": self.session_id,
                "prompt_version": self._prompt_version,
                "model": self._model_name,
            },
        }
        while True:
            decisions = {}
            # sync: each step is saved before the next one starts, so a crash loses only one.
            for mode, update in self._agent.stream(
                step, {**start, **options}, stream_mode=self._modes, durability="sync"
            ):
                if mode == "messages":
                    if partial := self._partial(draft, *update):
                        yield partial
                    continue
                for interrupt in update.get("__interrupt__", ()):
                    decisions[interrupt.id] = self._decide(Review(**interrupt.value))
                if opening := (update.get(READ_QUESTION) or {}).get("opening"):
                    yield Opening(scrub(remove_images(opening)))
                # Compression also returns messages, but those were shown when they were new.
                for node in ("model", "tools"):
                    yield from self._events((update.get(node) or {}).get("messages", ()))
            if not decisions:
                break
            step, start = Command(resume=decisions), self._thread
        answer = self.history[-1].text
        self._prune()
        self._audit.record(self.session_id, "answer", output=answer)
        if warning := self._limits.warning(self.session_id):
            logger.warning(warning)
            yield Notice(warning)
        yield Answer(answer)

    @staticmethod
    def _partial(draft: Draft, chunk: Any, metadata: dict[str, Any]) -> Partial | None:
        # Middleware calls models too, to read the question and to summarize.
        if metadata.get("langgraph_node") != "model" or metadata.get("lc_source"):
            return None
        return draft.add(chunk) if isinstance(chunk, AIMessageChunk) else None

    def _prune(self) -> None:
        """Keep only the finished state. Older checkpoints are needed only during a turn."""
        try:
            self._agent.checkpointer.prune([self.session_id], strategy="keep_latest")
        except NotImplementedError:
            pass  # The in-memory checkpointer of the tests.
        except Exception:
            logger.warning("Old checkpoints could not be pruned", exc_info=True)

    def _decide(self, review: Review) -> dict[str, bool]:
        approved = self._approve(review) is True
        self._audit.record(
            self.session_id,
            "review",
            inputs={"kind": review.kind, "reason": review.reason, "content": review.content},
            output="approved" if approved else "declined",
        )
        return {"approved": approved}

    def _events(self, messages: list[AnyMessage]) -> Iterator[Event]:
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    yield ToolRequested(call["name"])
            elif isinstance(message, ToolMessage) and isinstance(message.artifact, ToolResult):
                if hidden := message.additional_kwargs.get(HIDDEN_CELLS):
                    yield Notice(
                        f"{hidden} values in the data looked like instructions to the agent. "
                        "They were hidden from it."
                    )
                yield ToolFinished(message.name or "", message.artifact)
                title = message.artifact.input.get("title") or "figure"
                for image_id in message.artifact.figures:
                    if png := self._store.get_image(image_id):
                        yield FigureReady(title, png, image_id)
