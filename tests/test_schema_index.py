"""The index against throwaway schemas, with fake models, so nothing is downloaded."""

import hashlib
import re
from collections.abc import Iterator
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

from app.config import get_settings
from tools.schema_index import CANDIDATES, SchemaIndex, open_schema_index
from tools.schema_models import EMBEDDING_SIZE

pytestmark = pytest.mark.integration


class WordEmbeddings(Embeddings):
    """Texts that share words get similar vectors."""

    def __init__(self) -> None:
        self.embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.01] * EMBEDDING_SIZE
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_SIZE] += 1
        return vector


class Shop:
    """Three tables in a schema of their own, and an index over them."""

    def __init__(self, owner: Engine, schema: str, index: SchemaIndex, embeddings) -> None:
        self.owner, self.schema, self.index, self.embeddings = owner, schema, index, embeddings

    def run(self, *statements: str) -> None:
        with self.owner.begin() as connection:
            connection.execute(text(f'SET LOCAL search_path = "{self.schema}"'))
            for statement in statements:
                connection.execute(text(statement))

    def refresh(self):
        return self.index.refresh(self.owner, source_schema=self.schema, patterns={})


@pytest.fixture
def shop() -> Iterator[Shop]:
    settings = get_settings()
    owner = create_engine(settings.database_url)
    source, target = (f"test_{kind}_{uuid4().hex}" for kind in ("source", "index"))
    embeddings = WordEmbeddings()
    try:
        with owner.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{source}"'))
        with open_schema_index(settings, schema=target, embeddings=embeddings) as index:
            shop = Shop(owner, source, index, embeddings)
            shop.run(
                "CREATE TABLE invoices (id int PRIMARY KEY, total numeric)",
                "CREATE TABLE parcels (id int PRIMARY KEY, weight numeric)",
                "CREATE TABLE staff (id int PRIMARY KEY, wage numeric)",
                "COMMENT ON TABLE staff IS 'People who work here.'",
                "INSERT INTO staff VALUES (1, 10)",
            )
            yield shop
    finally:
        with owner.begin() as connection:
            for schema in (source, target):
                connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        owner.dispose()


def test_refresh_embeds_only_what_changed(shop: Shop) -> None:
    assert sorted(shop.refresh().embedded) == ["invoices", "parcels", "staff"]
    shop.run("INSERT INTO staff VALUES (2, 20)")  # New rows are not a schema change.
    assert shop.refresh().embedded == []
    assert shop.embeddings.embedded == 3
    shop.run("COMMENT ON TABLE staff IS 'Employees.'")
    report = shop.refresh()
    assert (report.embedded, report.removed, report.unchanged) == (["staff"], [], 2)


def test_a_renamed_table_is_found_under_its_new_name(shop: Shop) -> None:
    shop.refresh()
    assert shop.index.search("parcels weight", 1).names == ["parcels"]
    shop.run("ALTER TABLE parcels RENAME TO consignments")
    assert shop.index.search("parcels weight", 1).names == ["parcels"]  # Until the next refresh.
    report = shop.refresh()
    assert (report.embedded, report.removed) == (["consignments"], ["parcels"])
    assert shop.index.search("consignments weight", 1).names == ["consignments"]
    assert "parcels" not in shop.index.search("parcels weight", 10).names


def test_searches_do_not_affect_each_other(shop: Shop) -> None:
    shop.refresh()
    assert shop.index.search("total of all invoices", 1).names == ["invoices"]
    assert shop.index.search("wage of the staff", 1).names == ["staff"]
    assert [row["name"] for row in shop.index.full_text("wage of the staff")] == ["staff"]


@pytest.mark.parametrize("question", ["?!", "the of and", "it's 'quoted' | & ! :*", "a\x00b", "é"])
def test_odd_questions_do_not_fail(shop: Shop, question: str) -> None:
    shop.refresh()
    assert len(shop.index.search(question, 2).names) == 2


def test_a_check_renews_the_age_of_unchanged_tables(shop: Shop) -> None:
    shop.refresh()
    with shop.owner.begin() as connection:
        connection.execute(
            text(f"UPDATE {shop.index._table} SET indexed_at = now() - interval '2 days'")
        )
    assert shop.index.search("staff", 1).is_old
    shop.refresh()
    assert not shop.index.search("staff", 1).is_old


def test_large_k_is_not_cut_by_the_candidate_limit(shop: Shop) -> None:
    shop.run(*(f"CREATE TABLE extra_{n} (id int)" for n in range(CANDIDATES + 5)))
    shop.refresh()
    assert len(shop.index.dense("extra", CANDIDATES + 5)) == CANDIDATES + 5


def test_the_agent_role_cannot_read_the_index(shop: Shop, reader: Engine) -> None:
    shop.refresh()
    with reader.connect() as connection, pytest.raises(DBAPIError) as caught:
        connection.execute(text(f"SELECT * FROM {shop.index._table}"))
    assert caught.value.orig.sqlstate == "42501"
    # Nor are tables indexed that this role may not read.
    report = shop.index.refresh(reader, source_schema=shop.schema, patterns={})
    assert sorted(report.removed) == ["invoices", "parcels", "staff"]
