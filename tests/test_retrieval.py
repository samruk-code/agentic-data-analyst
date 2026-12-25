"""Search quality with the real model. The first run downloads it."""

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine

from app.config import get_settings
from eval.keyword_baseline import keyword_search
from eval.retrieval import evaluate, load_questions
from tools.schema_catalog import load_patterns, load_tables
from tools.schema_index import SchemaIndex, open_schema_index

# Measured: 0.82 on tune and 0.79 on held_out. One missed question costs at most 0.05.
RECALL_FLOOR = 0.72

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def index(reader: Engine) -> Iterator[SchemaIndex]:
    with open_schema_index(get_settings()) as index:
        index.refresh(reader)
        yield index


def test_labels_name_real_tables(reader: Engine) -> None:
    with reader.connect() as connection:
        tables = load_tables(connection)
    splits = load_questions()
    assert not set(splits["tune"]) & set(splits["held_out"])
    patterns = {pattern.lower() for group in load_patterns().values() for pattern in group}
    for questions in splits.values():
        for question, relevant in questions.items():
            assert set(relevant) <= set(tables), question
            assert question.lower() not in patterns


@pytest.mark.parametrize("split", ["tune", "held_out"])
def test_recall_stays_above_the_floor(index: SchemaIndex, reader: Engine, split: str) -> None:
    questions = load_questions()[split]
    found = evaluate(lambda question: index.search(question, 5).names, questions)
    with reader.connect() as connection:
        tables = list(load_tables(connection).values())
    before = evaluate(lambda question: keyword_search(question, tables, 5), questions)
    assert found["recall@5"] >= RECALL_FLOOR
    assert found["recall@5"] > before["recall@5"]
