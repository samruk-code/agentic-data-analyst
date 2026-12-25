"""Reads each question in the light of the conversation, with one small-model call."""

import logging
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.prompts import load_prompt
from agent.turns import is_summary, turn_starts
from tools.validation import truncate

logger = logging.getLogger(__name__)

RECENT_TURNS = 3
MAX_TEXT = 800
MAX_PLAN_STEPS = 6
MAX_OPENING = 200


class Intent(BaseModel):
    """How to read the user's latest message."""

    scope: Literal["analysis", "off_topic", "injection"] = Field(
        default="analysis", description="Whether this is a question for a data analyst"
    )
    kind: Literal["refinement", "new_query"] = Field(
        description="refinement if it only makes sense together with earlier turns"
    )
    standalone_question: str = Field(
        description="The message rewritten so that it can be understood on its own"
    )
    artifact_ids: list[str] = Field(
        default_factory=list, description="IDs of the stored results that a refinement builds on"
    )
    plan: list[str] = Field(
        default_factory=list, description="The analysis in 1 to 5 short steps, or empty"
    )
    opening: str = Field(
        default="", description="One short sentence for the user: what will be looked at"
    )


def _dialogue(messages: Sequence[AnyMessage]) -> str:
    """The summary and the last few questions and answers, without the tool traffic."""
    lines = [f"Summary of older turns: {m.text}" for m in messages if is_summary(m)]
    starts = turn_starts(messages)
    for start, end in list(pairwise([*starts, len(messages)]))[-RECENT_TURNS:]:
        lines.append(f"User: {truncate(messages[start].text, MAX_TEXT)}")
        answers = [m.text for m in messages[start:end] if isinstance(m, AIMessage) and m.text]
        if answers:
            lines.append(f"Analyst: {truncate(answers[-1], MAX_TEXT)}")
    return "\n".join(lines) or "(none)"


def classify(
    model: BaseChatModel, messages: Sequence[AnyMessage], artifacts: Mapping[str, dict[str, Any]]
) -> Intent:
    """Classify the last message. Any failure falls back to treating it as a new question."""
    question = messages[-1].text
    fallback = Intent(kind="new_query", standalone_question=question)
    results = "\n".join(
        f"- {key}: {truncate(item['question'], 200)} (columns: {', '.join(item['columns'])})"
        for key, item in artifacts.items()
    )
    request = (
        f"# EARLIER CONVERSATION\n{_dialogue(messages[:-1])}\n\n"
        f"# STORED RESULTS, OLDEST FIRST\n{results or '(none)'}\n\n# LATEST MESSAGE\n{question}"
    )
    try:
        intent = model.with_structured_output(Intent).invoke(
            [SystemMessage(load_prompt("intent_v3")), HumanMessage(request)],
            config={"run_name": "intent", "metadata": {"lc_source": "intent"}},
        )
    except Exception:
        logger.warning("The question could not be classified", exc_info=True)
        return fallback
    if not isinstance(intent, Intent):
        return fallback
    intent.plan = [truncate(step, 200) for step in intent.plan[:MAX_PLAN_STEPS]]
    intent.opening = truncate(intent.opening.strip(), MAX_OPENING)
    intent.artifact_ids = [key for key in dict.fromkeys(intent.artifact_ids) if key in artifacts]
    if len(messages) == 1 or not intent.standalone_question.strip():
        # Nothing to refine yet, so the user's own words are the best version.
        kept = {"plan", "scope", "opening"}
        return fallback.model_copy(update=intent.model_dump(include=kept))
    if intent.kind == "new_query":
        intent.artifact_ids = []
    return intent
