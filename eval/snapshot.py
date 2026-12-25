"""The frozen data behind the golden dataset: uv run python -m eval.snapshot [--write]

Without --write, it checks that the database still gives the expected answers.
"""

import argparse
import json
import sys
import tomllib
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Engine, create_engine, text

from app.config import get_settings
from app.db import create_personal_engine

GOLDEN_FILE = Path(__file__).with_name("golden.toml")
EXPECTED_FILE = Path(__file__).with_name("golden_expected.json")


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    sql: str | None = None
    match: Literal["any", "rows"] = "any"
    says: str | None = None
    not_says: str | None = None
    tools: list[str] = field(default_factory=lambda: ["sql_query_runner"])
    no_tools: list[str] = field(default_factory=list)
    max_tool_calls: int = 5
    before: list[str] = field(default_factory=list)
    approve: bool = False
    critical: bool = False
    must_pass: bool = False
    expected: list[list[Any]] | None = None


def load_cases() -> list[Case]:
    """The cases, with their frozen answers."""
    raw = tomllib.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["case"]
    answers = load_expected()["answers"] if EXPECTED_FILE.exists() else {}
    return [Case(**case, expected=answers.get(case["id"])) for case in raw]


def load_expected() -> dict[str, Any]:
    return json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))


def snapshot_id(engine: Engine) -> str:
    """A fingerprint of all rows in the shop. It does not depend on their order."""
    with engine.connect() as connection:
        tables = connection.scalars(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")
        ).all()
        parts = [
            f"SELECT '{table}' AS name, count(*) AS n, "
            f"coalesce(sum(('x' || substr(md5(t::text), 1, 12))::bit(48)::bigint), 0) AS total "
            f'FROM public."{table}" AS t'
            for table in tables
        ]
        # Dates, times, and floats must read the same on every server.
        connection.execute(text("SET LOCAL TimeZone = 'UTC'"))
        connection.execute(text("SET LOCAL DateStyle = 'ISO'"))
        query = (
            "SELECT substr(md5(string_agg(name || ':' || n || ':' || total, ',' ORDER BY name)), "
            f"1, 12) FROM ({' UNION ALL '.join(parts)}) AS sums"
        )
        return f"shop-{connection.scalar(text(query))}"


def compute_answers(engine: Engine, cases: list[Case]) -> dict[str, list[list[Any]]]:
    with engine.connect() as connection:
        return {
            case.id: [
                [float(value) if isinstance(value, Decimal) else value for value in row]
                for row in connection.execute(text(case.sql))
            ]
            for case in cases
            if case.sql
        }


def current_state() -> dict[str, Any]:
    settings = get_settings()
    owner, personal = create_engine(settings.database_url), create_personal_engine(settings)
    try:
        return {
            "snapshot": snapshot_id(owner),
            "answers": compute_answers(personal, load_cases()),
        }
    finally:
        owner.dispose()
        personal.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(prog="eval.snapshot")
    parser.add_argument("--write", action="store_true", help="freeze the current answers")
    state = current_state()
    if parser.parse_args().write:
        lines = json.dumps(state, indent=1, ensure_ascii=False)
        EXPECTED_FILE.write_text(lines + "\n", encoding="utf-8")
        print(f"Froze {len(state['answers'])} answers for {state['snapshot']}.")
        return 0
    if state != load_expected():
        print("The database does not match the golden dataset.", file=sys.stderr)
        return 1
    print(f"{state['snapshot']} matches.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
