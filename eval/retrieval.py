"""Measures schema search on hand-labelled questions: uv run python -m eval.retrieval"""

import tomllib
from collections.abc import Callable
from pathlib import Path

from app.config import get_settings
from app.db import create_readonly_engine
from eval.keyword_baseline import keyword_search
from tools.schema_catalog import load_tables
from tools.schema_index import SchemaIndex, open_schema_index

QUESTIONS_FILE = Path(__file__).with_name("schema_questions.toml")
KS = (1, 3, 5)
Search = Callable[[str], list[str]]


def load_questions() -> dict[str, dict[str, list[str]]]:
    return tomllib.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def recall(found: list[str], relevant: list[str], k: int) -> float:
    return len(set(found[:k]) & set(relevant)) / len(relevant)


def evaluate(search: Search, questions: dict[str, list[str]]) -> dict[str, float]:
    """Recall@k averaged over the questions, and the mean reciprocal rank of the first hit."""
    totals = {**{f"recall@{k}": 0.0 for k in KS}, "MRR": 0.0}
    for question, relevant in questions.items():
        found = search(question)
        for k in KS:
            totals[f"recall@{k}"] += recall(found, relevant, k)
        ranks = [rank for rank, name in enumerate(found, 1) if name in relevant]
        totals["MRR"] += 1 / ranks[0] if ranks else 0
    return {name: total / len(questions) for name, total in totals.items()}


def index_methods(index: SchemaIndex) -> dict[str, Search]:
    def names(rows: list[dict]) -> list[str]:
        return [row["name"] for row in rows]

    return {
        "dense": lambda q: names(index.dense(q)),
        "full text": lambda q: names(index.full_text(q)),
        "hybrid": lambda q: names(index.hybrid(q)),
    }


def main() -> None:
    settings = get_settings()
    engine = create_readonly_engine(settings)
    try:
        with open_schema_index(settings) as index, engine.connect() as connection:
            index.refresh(engine)
            tables = list(load_tables(connection).values())
            methods = {
                "keyword (before)": lambda q: keyword_search(q, tables, 10),
                **index_methods(index),
            }
            print("| Questions | Search | recall@1 | recall@3 | recall@5 | MRR |")
            print("|---|---|---|---|---|---|")
            for split, questions in load_questions().items():
                for name, search in methods.items():
                    scores = evaluate(search, questions)
                    cells = " | ".join(f"{score:.2f}" for score in scores.values())
                    print(f"| {split} ({len(questions)}) | {name} | {cells} |")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
