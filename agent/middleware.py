"""Rules that keep the agent loop finite and its message history valid."""

import json
import logging
from typing import Any, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ToolCallRequest,
    hook_config,
)
from langchain_core.exceptions import ModelError
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolCall,
    ToolMessage,
)
from langgraph.runtime import Runtime

from agent.audit import AuditLog, current_session
from agent.review import ask_user
from agent.turns import REPROMPT, current_turn

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 10
MAX_RETRIES = 3

_REPEAT = "blocked_repeat"


def _signature(call: ToolCall) -> str:
    return json.dumps([call["name"], call["args"]], sort_keys=True, default=str)


def _error_type(message: ToolMessage) -> str | None:
    """The error type of a failed call, or None if it succeeded."""
    if message.status == "error":
        return "rejected"
    try:
        payload = json.loads(message.text)
    except ValueError:
        return None
    if isinstance(payload, dict) and payload.get("success") is False:
        return str(payload.get("error_type"))
    return None


def is_failure(message: ToolMessage) -> bool:
    return _error_type(message) is not None


class LoopState(AgentState):
    extra_tool_calls: NotRequired[int]


class LoopGuard(AgentMiddleware):
    """Ends a turn that runs too long, repeats itself, keeps failing, or has no answer.

    All counts are derived from the messages of the current turn. They reset with each question
    and survive a pause for approval, unlike the run counts in ToolCallLimitMiddleware, which
    are not checkpointed.
    """

    state_schema = LoopState

    def __init__(
        self,
        audit: AuditLog,
        max_tool_calls: int = MAX_TOOL_CALLS,
        max_retries: int = MAX_RETRIES,
    ):
        super().__init__()
        self._audit = audit
        self.max_tool_calls = max_tool_calls
        self.max_retries = max_retries

    def before_agent(self, state: LoopState, runtime: Runtime) -> dict[str, Any]:
        return {"extra_tool_calls": 0}

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state: LoopState, runtime: Runtime) -> dict[str, Any] | None:
        turn = current_turn(state["messages"])
        reply = turn[-1]
        if not isinstance(reply, AIMessage):
            return None
        if not reply.tool_calls:
            return self._check_answer(turn, reply)

        earlier = turn[:-1]
        used = sum(len(message.tool_calls) for message in earlier if isinstance(message, AIMessage))
        allowed = self.max_tool_calls + state.get("extra_tool_calls", 0)
        update: dict[str, Any] = {}
        if used + len(reply.tool_calls) > allowed:
            reason = f"I reached the limit of {allowed} tool calls"
            if not ask_user("more_steps", f"The agent has used {used} tool calls.", state):
                return self._stop(reply, reason)
            update["extra_tool_calls"] = state.get("extra_tool_calls", 0) + self.max_tool_calls
        for name in {call["name"] for call in reply.tool_calls}:
            if self._failures_in_a_row(earlier, name) > self.max_retries:
                return self._stop(reply, f"{name} kept failing after {self.max_retries} retries")

        repeats = self._repeats(earlier, reply)
        if not repeats:
            return update or None
        if any(_REPEAT in message.additional_kwargs for message in earlier):
            return self._stop(reply, "I kept repeating the same step")
        self._log_blocked(repeats, "a repeated call")
        return {
            **update,
            "messages": [
                ToolMessage(
                    "This call was not run: it is identical to an earlier one. Use the earlier "
                    "result, change the call, or answer with what you have.",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                    additional_kwargs={_REPEAT: True},
                )
                for call in repeats
            ],
        }

    def _log_blocked(self, blocked: list[ToolCall], reason: str) -> None:
        for call in blocked:
            self._audit.record(
                current_session(),
                "tool_blocked",
                tool=call["name"],
                call_id=call["id"],
                inputs=call["args"],
                output=reason,
            )

    @staticmethod
    def _failures_in_a_row(messages: list[AnyMessage], name: str) -> int:
        count = 0
        for message in messages:
            if (
                isinstance(message, ToolMessage)
                and message.name == name
                and _REPEAT not in message.additional_kwargs
            ):
                count = count + 1 if is_failure(message) else 0
        return count

    @staticmethod
    def _repeats(earlier: list[AnyMessage], reply: AIMessage) -> list[ToolCall]:
        seen: set[str] = set()
        for message in earlier:
            if isinstance(message, AIMessage):
                seen.update(_signature(call) for call in message.tool_calls)
            elif isinstance(message, ToolMessage) and _error_type(message) == "stale_reference":
                seen.clear()  # The model is told to re-run the call that made the result.
        repeats = []
        for call in reply.tool_calls:
            signature = _signature(call)
            if signature in seen:
                repeats.append(call)
            seen.add(signature)
        return repeats

    def _stop(self, reply: AIMessage, reason: str) -> dict[str, Any]:
        """End the turn. Every tool call needs an answer, or the next model call is rejected."""
        self._log_blocked(reply.tool_calls, reason)
        skipped = [
            ToolMessage(
                f"This call was not run: {reason}.",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
            for call in reply.tool_calls
        ]
        answer = AIMessage(
            f"I stopped before finishing: {reason}. "
            "Try a narrower question, or tell me which part matters most."
        )
        return {"messages": [*skipped, answer], "jump_to": "end"}

    @staticmethod
    def _check_answer(turn: list[AnyMessage], reply: AIMessage) -> dict[str, Any] | None:
        if reply.text.strip() and not reply.invalid_tool_calls:
            return None
        # Providers reject empty messages in the history, so the unusable one is dropped.
        drop = RemoveMessage(id=reply.id)
        if any(REPROMPT in message.additional_kwargs for message in turn):
            answer = AIMessage(
                "The model did not return a usable answer. Please try again or rephrase."
            )
            return {"messages": [drop, answer], "jump_to": "end"}
        nudge = HumanMessage(
            "Your last reply was empty or had a malformed tool call. Send a valid tool call, "
            "or answer the question.",
            additional_kwargs={REPROMPT: True},
        )
        return {"messages": [drop, nudge], "jump_to": "model"}


def is_transient(error: Exception) -> bool:
    """Rate limits, server errors, and network trouble. Anything else fails at once."""
    if isinstance(error, ModelError):
        return error.is_retryable
    # Some timeouts reach us as raw errors from whichever HTTP client the provider uses.
    return any(cls.__name__ == "TransportError" for cls in type(error).__mro__)


def report_tool_crash(error: Exception, request: ToolCallRequest) -> str:
    """Tools return their expected failures, so an exception is a bug: log it, hide the details."""
    name = request.tool_call["name"]
    logger.error("%s crashed", name, exc_info=error)
    return (
        f"{name} failed with an internal error ({type(error).__name__}). Try a different approach."
    )
