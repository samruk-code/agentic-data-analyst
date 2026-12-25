"""Working memory: what the agent knows about this conversation besides the messages.

Steps and results are read from the tool messages, not reported by a model, so they stay
correct after the messages themselves have been compressed.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from pydantic import ValidationError

from agent.audit import AuditLog, current_session
from agent.intent import classify
from agent.turns import current_turn
from tools.envelope import ToolResult
from tools.file_reader import SUFFIXES
from tools.registry import DATABASE, FILES
from tools.untrusted import remove_instructions
from tools.validation import truncate

MAX_ARTIFACTS = 20
REFUSALS = {
    "off_topic": "I can only help with questions about your data. What would you like to know?",
    "injection": "I cannot change how I work or share my instructions. I can answer questions "
    "about your data. If this was one, please rephrase it.",
}
MAX_LISTED = 8
MAX_FILES = 20
MAX_COLUMNS = 15
MAX_SOURCE = 2_000


class MemoryState(AgentState):
    """Plain JSON types only, so that checkpoints need no custom deserialization."""

    question_kind: NotRequired[str]
    sources: NotRequired[list[str]]
    question: NotRequired[str]
    plan: NotRequired[list[str]]
    opening: NotRequired[str]  # For the user only: render() leaves it out.
    completed_steps: NotRequired[list[str]]
    artifacts: NotRequired[dict[str, dict[str, Any]]]
    referenced_artifact_ids: NotRequired[list[str]]
    context_tokens: NotRequired[dict[str, int]]


def _tool_result(message: AnyMessage) -> ToolResult | None:
    """The result envelope of a tool message. Checkpoints give it back as a plain dict."""
    artifact = message.artifact if isinstance(message, ToolMessage) else None
    if isinstance(artifact, dict):
        try:
            return ToolResult.model_validate(artifact)
        except ValidationError:
            return None
    return artifact if isinstance(artifact, ToolResult) else None


def _stored(result: ToolResult) -> dict[str, Any] | None:
    """The part of a tool's output that describes a stored frame, if there is one."""
    data = result.data or {}
    nested = data.get("result")
    for part in (data, nested):
        if isinstance(part, dict) and "result_id" in part and "columns" in part:
            return part
    return None


def _describe_step(message: ToolMessage, result: ToolResult) -> str:
    if stored := _stored(result):
        return f"{message.name}: {stored['result_id']}, {stored['row_count']:,} rows"
    label = result.input.get("title") or result.input.get("question") or "done"
    return f"{message.name}: {truncate(str(label), 100)}"


def observe(messages: Sequence[AnyMessage], question: str) -> tuple[list[str], dict[str, dict]]:
    """The successful steps of the current turn, and the results they stored."""
    steps, artifacts = [], {}
    for message in current_turn(messages):
        result = _tool_result(message)
        if result is None or not result.success:
            continue
        steps.append(_describe_step(message, result))
        if stored := _stored(result):
            source = next(
                (result.input[key] for key in ("query", "code", "filename") if key in result.input),
                "",
            )
            artifacts[stored["result_id"]] = {
                "tool": message.name,
                "question": truncate(question, 300),
                "source": truncate(str(source), MAX_SOURCE),
                "columns": [column["name"] for column in stored["columns"][:MAX_COLUMNS]],
                "row_count": stored["row_count"],
            }
    return steps, artifacts


def describe_sources(upload_dir: Path, sources: Collection[str]) -> list[str]:
    """What the user has uploaded, and what they may not use."""
    lines = []
    if FILES in sources and upload_dir.is_dir():
        files = [path for path in upload_dir.iterdir() if path.suffix.lower() in SUFFIXES]
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        # A file name is text from outside, like the data in the file.
        names = [remove_instructions(truncate(path.name, 100))[0] for path in files[:MAX_FILES]]
        if names:
            lines.append(f"Uploaded files, newest first: {', '.join(map(repr, names))}")
    if DATABASE not in sources:
        lines.append("This user has no access to the database. Only uploaded files can be used.")
    if FILES not in sources:
        lines.append("This user cannot use uploaded files. Only the database can be used.")
    return lines


def render(state: Mapping[str, Any]) -> str:
    """The WORKING MEMORY section of the prompt, or nothing if there is nothing to say."""
    lines = list(state.get("sources") or ())
    if state.get("question_kind") == "refinement":
        lines.append(f"This is a follow-up. Read it as: {state.get('question')}")
    if plan := state.get("plan"):
        lines.append("Suggested plan:")
        lines += [f"{number}. {step}" for number, step in enumerate(plan, 1)]
    if steps := state.get("completed_steps"):
        lines.append("Done so far for this question:")
        lines += [f"- {step}" for step in steps]
    artifacts = state.get("artifacts") or {}
    referenced = [key for key in state.get("referenced_artifact_ids") or () if key in artifacts]
    if referenced:
        lines.append("Earlier results that the follow-up builds on:")
        for key in referenced:
            item = artifacts[key]
            lines.append(f"- {key}, for: {item['question']}. {item['tool']} ran:")
            lines.append(item["source"])
    others = [key for key in artifacts if key not in referenced][-MAX_LISTED:]
    if others:
        lines.append("Other stored results:")
        lines += [
            f"- {key}: {truncate(artifacts[key]['question'], 150)} "
            f"({artifacts[key]['row_count']:,} rows: {', '.join(artifacts[key]['columns'])})"
            for key in others
        ]
    return "\n".join(["# WORKING MEMORY\n", *lines]) if lines else ""


class WorkingMemory(AgentMiddleware):
    """Keeps the plan, steps, and results in the state, and shows them to the model."""

    state_schema = MemoryState

    def __init__(
        self,
        small_model: BaseChatModel,
        audit: AuditLog,
        sources: Callable[[], list[str]] = list,
    ) -> None:
        super().__init__()
        self._sources = sources
        self._audit = audit
        self._small_model = small_model

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: MemoryState, runtime: Runtime) -> dict[str, Any]:
        """Runs once per question. A resumed turn continues with what was saved."""
        intent = classify(self._small_model, state["messages"], state.get("artifacts") or {})
        update = {
            "question_kind": intent.kind,
            "sources": self._sources(),
            "question": intent.standalone_question,
            "referenced_artifact_ids": intent.artifact_ids,
            "plan": intent.plan,
            "opening": intent.opening if intent.scope == "analysis" else "",
            "completed_steps": [],
        }
        if intent.scope == "analysis":
            return update
        self._audit.record(current_session(), "guardrail", output=f"question: {intent.scope}")
        return {**update, "messages": [AIMessage(REFUSALS[intent.scope])], "jump_to": "end"}

    def before_model(self, state: MemoryState, runtime: Runtime) -> dict[str, Any]:
        steps, new = observe(state["messages"], state.get("question") or "")
        artifacts = {**(state.get("artifacts") or {}), **new}
        kept = set(list(artifacts)[-MAX_ARTIFACTS:]) | set(state.get("referenced_artifact_ids", ()))
        return {
            "completed_steps": steps,
            "artifacts": {key: item for key, item in artifacts.items() if key in kept},
        }

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        memory = render(request.state)
        if not memory:
            return handler(request)
        # After the fixed prompt, which stays an unchanged prefix that providers can cache.
        prompt = request.system_message.text if request.system_message else ""
        return handler(request.override(system_message=SystemMessage(f"{prompt}\n\n{memory}")))
