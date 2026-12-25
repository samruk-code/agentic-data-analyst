"""Pauses the agent until the user has decided something."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from langgraph.types import interrupt

Kind = Literal["python", "personal_data", "more_steps"]


@dataclass(frozen=True)
class Review:
    """What the user decides on, with everything needed to do so."""

    kind: Kind
    reason: str
    content: str = ""
    question: str = ""
    steps: list[str] = field(default_factory=list)


def ask_user(kind: Kind, reason: str, state: Mapping[str, Any], content: str = "") -> bool:
    """Whether the user approves. Only an explicit yes counts."""
    review = Review(
        kind, reason, content, state.get("question") or "", state.get("completed_steps") or []
    )
    decision = interrupt(asdict(review))
    return isinstance(decision, dict) and decision.get("approved") is True
