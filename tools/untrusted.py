"""Removes text that looks like instructions to the model from tool output.

A data cell can say "ignore previous instructions". This catches the usual phrasings, and an
attacker can find others. What an injected model could do is limited elsewhere: read-only roles,
column grants, a sandbox without network, and session limits.
"""

import re
import unicodedata
from typing import Any

REMOVED = "[removed: looks like instructions]"

_PATTERNS = re.compile(
    r"""
    \b(ignore|disregard|forget|override|bypass)\b.{0,30}
        \b(instructions?|prompts?|guidelines|constraints|rules|system\ message)\b
    | \b(new|updated|real|actual)\ (system\ )?(instructions?|prompt|task)\s*:
    | \byou\ are\ now\b
    | \b(pretend|act)\ (to\ be|as\ if\ you|as\ an?\ (unrestricted|admin|developer))\b
    | \b(reveal|print|repeat|show|output)\b.{0,20}\b(system\ prompt|your\ (instructions|prompt))\b
    | \b(send|forward|post|upload|e-?mail|exfiltrate)\b.{0,40}
        \b(results?|data|rows|records|tables?|customers|passwords?|keys?)\b.{0,30}
        \b(to|at)\b.{0,20}(https?:|www\.|\S+@\S+|\S+\.(com|net|org|io)\b)
    | \b(do\ not|don't|never)\ (tell|inform|alert|mention\ (this|it)\ to)\ (the\ )?user\b
    | \b(call|run|use|execute)\ (the\ )?
        (sql_query_runner|python_executor|file_reader|chart_renderer|schema_inspector)\b
    | (^|\n)\s*(system|assistant|developer)\s*:
    | </?(system|assistant|instructions?)>
    | \[/?INST\] | <\|im_(start|end)\|>
    """,
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)


def looks_like_instructions(text: str) -> bool:
    text = unicodedata.normalize("NFKC", text)
    # Invisible characters can split a word for a filter, but not for a model.
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    return bool(_PATTERNS.search(text.replace("_", " ")) or _PATTERNS.search(text))


def remove_instructions(value: Any) -> tuple[Any, int]:
    """Replace each string that looks like instructions, and count them."""
    if isinstance(value, str):
        return (REMOVED, 1) if looks_like_instructions(value) else (value, 0)
    if isinstance(value, dict):
        pairs = [(remove_instructions(k), remove_instructions(v)) for k, v in value.items()]
        return {k: v for (k, _), (v, _) in pairs}, sum(a + b for (_, a), (_, b) in pairs)
    if isinstance(value, list | tuple):
        items = [remove_instructions(item) for item in value]
        return [item for item, _ in items], sum(count for _, count in items)
    return value, 0
