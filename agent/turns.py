"""Finds the turns in a message history."""

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage

REPROMPT = "reprompt"


def is_summary(message: AnyMessage) -> bool:
    return message.additional_kwargs.get("lc_source") == "summarization"


def turn_starts(messages: Sequence[AnyMessage]) -> list[int]:
    """Where each question is. Our own re-prompts and summaries are not from the user."""
    return [
        index
        for index, message in enumerate(messages)
        if isinstance(message, HumanMessage)
        and REPROMPT not in message.additional_kwargs
        and not is_summary(message)
    ]


def current_turn(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Everything after the user's latest question."""
    starts = turn_starts(messages)
    return list(messages[starts[-1] + 1 :] if starts else messages)
