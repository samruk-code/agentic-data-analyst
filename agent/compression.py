"""Replaces older turns with a summary when the context nears its token budget."""

import logging
from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, RemoveMessage
from langgraph.runtime import Runtime

from agent.budget import TokenBudget, count_tokens, measure, reported_tokens
from agent.memory import MemoryState, render
from agent.prompts import load_prompt
from agent.turns import turn_starts

logger = logging.getLogger(__name__)

KEEP_TURNS = 2


class TurnCompression(SummarizationMiddleware):
    """Keeps the current question and the last two finished turns as they are.

    The stock middleware counts messages, so it can cut a turn in half. This one cuts only
    between turns. It keeps fewer finished turns if two of them alone would fill the budget.
    """

    state_schema = MemoryState

    def __init__(self, small_model: BaseChatModel, budget: TokenBudget, fixed_tokens: int) -> None:
        super().__init__(
            small_model,
            trigger=("tokens", budget.threshold),
            token_counter=count_tokens,
            summary_prompt=load_prompt("summary_v1"),
            trim_tokens_to_summarize=None,  # The default silently drops all but 4,000 tokens.
        )
        self._budget = budget
        self._fixed_tokens = fixed_tokens

    def before_model(self, state: MemoryState, runtime: Runtime) -> dict[str, Any]:
        memory = render(state)
        messages = state["messages"]
        layers = measure(messages, fixed=self._fixed_tokens, memory=memory)
        if max(sum(layers.values()), reported_tokens(messages)) < self._budget.threshold:
            return {"context_tokens": layers}
        try:
            update = super().before_model(state, runtime)
        except Exception:
            # A long context still works. It only costs more.
            logger.warning("The conversation could not be summarized", exc_info=True)
            update = None
        if not update:
            return {"context_tokens": layers}
        kept = [m for m in update["messages"] if not isinstance(m, RemoveMessage)]
        layers = measure(kept, fixed=self._fixed_tokens, memory=memory)
        return {**update, "context_tokens": layers}

    def _should_summarize(self, messages: list[AnyMessage], total_tokens: int) -> bool:
        return True  # before_model has already checked the whole context, not just messages.

    def _determine_cutoff_index(self, messages: list[AnyMessage]) -> int:
        starts = turn_starts(messages)
        if len(starts) < 2:
            return 0
        room = self._budget.threshold - self._fixed_tokens
        cutoff = starts[-1]
        for start in reversed(starts[-1 - KEEP_TURNS : -1]):
            if count_tokens(messages[start:]) > room:
                break
            cutoff = start
        # Without an older turn there would be nothing to summarize but the summary itself.
        return cutoff if starts[0] < cutoff else 0
