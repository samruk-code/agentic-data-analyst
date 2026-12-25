"""LangSmith setup, and a local record of what each turn did."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any
from uuid import UUID

import langsmith
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.outputs import LLMResult

from agent.audit import AuditLog
from agent.middleware import is_failure
from app.config import Settings
from tools.privacy import scrub_data


def mask_traces(audit: AuditLog) -> Callable[[Any], Any]:
    """Cleans what LangSmith gets. After approved personal data, it gets no content at all.

    Names cannot be recognized by their form, so cleaning alone would let them through.
    """

    def mask(data: Any) -> Any:
        return {"hidden": "personal data"} if audit.any_personal_data else scrub_data(data)

    return mask


def configure_tracing(settings: Settings, audit: AuditLog) -> langsmith.Client | None:
    """Turn LangSmith on or off. It reads os.environ, which .env values never reach."""
    key = settings.langsmith_api_key.get_secret_value()
    if not settings.langsmith_tracing or not key:
        langsmith.configure(enabled=False)
        return None
    client = langsmith.Client(api_key=key, anonymizer=mask_traces(audit))
    langsmith.configure(client=client, enabled=True, project_name=settings.langsmith_project)
    return client


@dataclass
class Step:
    kind: str
    name: str
    seconds: float
    ok: bool = True
    input_tokens: int = 0
    output_tokens: int = 0


class TurnTrace(BaseCallbackHandler):
    """Records every model and tool call of one turn. Tools may run in parallel threads."""

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self._started: dict[UUID, tuple[str, float]] = {}
        self._lock = Lock()

    def _start(self, run_id: UUID, name: str) -> None:
        with self._lock:
            self._started[run_id] = (name, time.monotonic())

    def _finish(self, run_id: UUID, kind: str, **details: Any) -> None:
        with self._lock:
            if started := self._started.pop(run_id, None):
                name, start = started
                self.steps.append(Step(kind, name, time.monotonic() - start, **details))

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        metadata = kwargs.get("metadata") or {}
        name = metadata.get("ls_model_name") or "model"
        if purpose := metadata.get("lc_source"):  # A helper call: intent or summarization.
            name = f"{name} ({purpose})"
        self._start(run_id, name)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        usage = getattr(response.generations[0][0], "message", None)
        usage = getattr(usage, "usage_metadata", None) or {}
        self._finish(
            run_id,
            "model",
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "model", ok=False)

    def on_tool_start(
        self, serialized: Any, input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._start(run_id, (serialized or {}).get("name") or "tool")

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(
            run_id, "tool", ok=not (isinstance(output, ToolMessage) and is_failure(output))
        )

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "tool", ok=False)

    def summary(self) -> str:
        tokens_in = sum(step.input_tokens for step in self.steps)
        tokens_out = sum(step.output_tokens for step in self.steps)
        models = sum(step.kind == "model" for step in self.steps)
        return (
            f"{models} model calls, {len(self.steps) - models} tool calls, "
            f"{tokens_in:,} tokens in, {tokens_out:,} out"
        )

    def details(self) -> str:
        lines = []
        for number, step in enumerate(self.steps, 1):
            line = f"{number:>2}. {step.kind:<5} {step.name:<40} {step.seconds:6.1f}s"
            if step.kind == "model" and step.ok:
                line += f"  {step.input_tokens:,} in, {step.output_tokens:,} out"
            lines.append(line if step.ok else f"{line}  failed")
        return "\n".join([*lines, self.summary()])
