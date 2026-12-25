from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from app.config import get_settings
from app.db import create_readonly_engine
from tools.store import ResultStore


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if "live" not in config.option.markexpr:
        skip = pytest.mark.skip(reason="uses API quota: select it with -m live")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def store(tmp_path: Path) -> ResultStore:
    return ResultStore(tmp_path / "artifacts")


@pytest.fixture(scope="session")
def reader() -> Iterator[Engine]:
    """The read-only connection that the tools use. Needs docker compose."""
    engine = create_readonly_engine(get_settings())
    yield engine
    engine.dispose()
