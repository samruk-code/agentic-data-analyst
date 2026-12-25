"""The keyword search that schema_inspector used before Phase 4, kept as a baseline."""

import re
from typing import Any

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "did", "do", "does", "for", "from", "had", "has",
    "have", "how", "in", "is", "it", "last", "many", "me", "most", "much", "my", "of", "on", "or",
    "our", "per", "show", "than", "that", "the", "their", "this", "to", "top", "was", "we", "were",
    "what", "when", "which", "who", "why", "with",
}  # fmt: skip


def _words(value: str | None) -> set[str]:
    words = set()
    for word in re.findall(r"[a-z0-9]+", (value or "").lower()):
        if word in _STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(word)
    return words


def _score(question: set[str], table: dict[str, Any]) -> int:
    column_names = set().union(*(_words(column["name"]) for column in table["columns"]))
    comments = _words(table.get("description")).union(
        *(_words(column.get("description")) for column in table["columns"])
    )
    return (
        5 * len(question & _words(table["table"]))
        + 2 * len(question & column_names)
        + len(question & comments)
    )


def keyword_search(question: str, tables: list[dict[str, Any]], k: int) -> list[str]:
    words = _words(question)
    scores = {table["table"]: _score(words, table) for table in tables}
    return sorted((name for name in scores if scores[name]), key=lambda name: -scores[name])[:k]
