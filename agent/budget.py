"""Token budget of one model call, split into the layers that make up its context."""

from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import BaseTool

from agent.turns import is_summary, turn_starts

# JSON full of numbers and IDs takes more tokens than prose, which averages 4.
CHARS_PER_TOKEN = 3.0


@dataclass(frozen=True)
class TokenBudget:
    total: int = 24_000
    output_reserve: int = 4_000
    compress_at: float = 0.8

    @property
    def threshold(self) -> int:
        """Input tokens at which older turns are compressed."""
        return int((self.total - self.output_reserve) * self.compress_at)


def count_tokens(messages: Sequence[AnyMessage], tools: list[BaseTool] | None = None) -> int:
    return count_tokens_approximately(messages, chars_per_token=CHARS_PER_TOKEN, tools=tools)


def count_text(text: str) -> int:
    return count_tokens([SystemMessage(text)]) if text else 0


def measure(messages: Sequence[AnyMessage], *, fixed: int, memory: str) -> dict[str, int]:
    """Estimated tokens per layer. fixed is the size of the system prompt and tool schemas."""
    starts = turn_starts(messages)
    current = starts[-1] if starts else 0
    return {
        "prompt and tools": fixed,
        "working memory": count_text(memory),
        "summary": count_tokens([m for m in messages[:current] if is_summary(m)]),
        "recent turns": count_tokens([m for m in messages[:current] if not is_summary(m)]),
        "current turn": count_tokens(messages[current:]),
    }


def reported_tokens(messages: Sequence[AnyMessage]) -> int:
    """What the provider counted for the latest model call, or 0 if it did not say."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return (message.usage_metadata or {}).get("total_tokens", 0)
    return 0
