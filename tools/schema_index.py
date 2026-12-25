"""The search index over table definitions, in pgvector.

It lives in its own schema, which the agent's database role cannot read. The index only ranks
tables. What the model sees is read from the live database: see schema_inspector.
"""

import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_postgres.v2.hybrid_search_config import reciprocal_rank_fusion
from sqlalchemy import Connection, Engine, create_engine, text

from app.config import Settings
from tools.schema_catalog import (
    describe,
    document,
    fingerprint,
    load_patterns,
    load_tables,
    sample_rows,
)
from tools.schema_models import (
    EMBEDDING_MODEL,
    EMBEDDING_SIZE,
    LocalEmbeddings,
)

INDEX_SCHEMA = "schema_catalog"
TABLE = "table_documents"
CANDIDATES = 20
MAX_AGE = timedelta(hours=24)


@dataclass(frozen=True)
class Found:
    """Table names, best first, and when the index was last checked against the database."""

    names: list[str]
    indexed_at: datetime | None

    @property
    def is_old(self) -> bool:
        return self.indexed_at is not None and datetime.now(UTC) - self.indexed_at > MAX_AGE


class SchemaRetriever(Protocol):
    def search(self, question: str, k: int) -> Found: ...


@dataclass(frozen=True)
class IndexReport:
    embedded: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0

    def __str__(self) -> str:
        parts = [f"{self.unchanged} unchanged"]
        for label, names in (("embedded", self.embedded), ("removed", self.removed)):
            if names:
                parts.insert(0, f"{len(names)} {label} ({', '.join(names)})")
        return ", ".join(parts)


class SchemaIndex:
    """Create it with open_schema_index."""

    def __init__(
        self,
        owner: Engine,
        store_engine: PGEngine,
        embeddings: Embeddings,
        *,
        schema: str,
    ) -> None:
        self._owner = owner
        self._table = f'"{schema}"."{TABLE}"'
        with owner.begin() as connection:
            # Two processes may start at once, and CREATE ... IF NOT EXISTS alone can still clash.
            self._lock(connection)
            # Committed on its own, because the vector store uses another connection.
            with owner.begin() as setup:
                setup.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            exists = connection.scalar(text("SELECT to_regclass(:name)"), {"name": self._table})
            if exists is None:
                store_engine.init_vectorstore_table(
                    TABLE,
                    EMBEDDING_SIZE,
                    schema_name=schema,
                    metadata_columns=[
                        Column("table_name", "TEXT", nullable=False),
                        Column("fingerprint", "TEXT", nullable=False),
                        Column("indexed_at", "TIMESTAMPTZ", nullable=False),
                    ],
                    store_metadata=False,
                )
        self._embeddings = embeddings
        self._store = PGVectorStore.create_sync(
            store_engine,
            embeddings,
            TABLE,
            schema_name=schema,
            metadata_columns=["table_name", "fingerprint", "indexed_at"],
            metadata_json_column=None,
        )

    def _lock(self, connection: Connection) -> None:
        """Held until the transaction ends."""
        connection.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:name))"), {"name": self._table}
        )

    def refresh(
        self,
        source: Engine,
        *,
        source_schema: str = "public",
        patterns: Mapping[str, Sequence[str]] | None = None,
    ) -> IndexReport:
        """Bring the index in line with the database. Embeds only what is new or changed.

        source should connect as the agent's role, so that only tables it may read are indexed.
        """
        patterns = load_patterns() if patterns is None else patterns
        with self._owner.begin() as lock, source.connect() as connection:
            self._lock(lock)
            tables = load_tables(connection, source_schema)
            definitions = {
                name: describe(table, patterns.get(name, ())) for name, table in tables.items()
            }
            wanted = {n: fingerprint(d, EMBEDDING_MODEL) for n, d in definitions.items()}
            rows = lock.execute(text(f"SELECT table_name, fingerprint FROM {self._table}"))
            indexed = {row.table_name: row.fingerprint for row in rows}
            changed = [name for name in wanted if indexed.get(name) != wanted[name]]
            removed = [name for name in indexed if name not in wanted]
            now = datetime.now(UTC)
            documents = [
                Document(
                    document(
                        definitions[name], sample_rows(connection, tables[name], source_schema)
                    ),
                    metadata={
                        "table_name": name,
                        "fingerprint": wanted[name],
                        "indexed_at": now,
                    },
                )
                for name in changed
            ]
            if documents:
                self._store.add_documents(documents, ids=[self._id(name) for name in changed])
            if removed:
                self._store.delete([self._id(name) for name in removed])
        with self._owner.begin() as connection:
            # Unchanged tables were checked too. Without this they would look out of date.
            connection.execute(text(f"UPDATE {self._table} SET indexed_at = :now"), {"now": now})
        return IndexReport(changed, removed, len(wanted) - len(changed))

    @staticmethod
    def _id(table: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, table))

    def dense(self, question: str, k: int = CANDIDATES) -> list[dict]:
        found = self._store.similarity_search_with_score_by_vector(
            self._embeddings.embed_query(question), k=k
        )
        return [
            {"name": doc.metadata["table_name"], "text": doc.page_content, "distance": distance}
            for doc, distance in found
        ]

    def full_text(self, question: str, k: int = CANDIDATES) -> list[dict]:
        """Tables that share any word with the question.

        HybridSearchConfig would require every word to match, which whole questions never do.
        """
        query = text(f"""
            WITH query AS (
                SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS words
                FROM unnest(to_tsvector('english', :question))
            )
            SELECT table_name AS name, content AS text,
                   ts_rank(to_tsvector('english', content), words, 1) AS distance
            FROM {self._table}, query
            WHERE to_tsvector('english', content) @@ words
            ORDER BY distance DESC, table_name
            LIMIT :k
        """)
        with self._owner.connect() as connection:
            rows = connection.execute(query, {"question": question.replace("\x00", " "), "k": k})
            return [dict(row) for row in rows.mappings()]

    def hybrid(self, question: str, k: int = CANDIDATES) -> list[dict]:
        return list(
            reciprocal_rank_fusion(self.dense(question), self.full_text(question), fetch_top_k=k)
        )

    def search(self, question: str, k: int) -> Found:
        best = self.hybrid(question, k)
        with self._owner.connect() as connection:
            checked = connection.scalar(text(f"SELECT min(indexed_at) FROM {self._table}"))
        return Found([item["name"] for item in best], checked)


@contextmanager
def open_schema_index(
    settings: Settings,
    *,
    schema: str = INDEX_SCHEMA,
    embeddings: Embeddings | None = None,
) -> Iterator[SchemaIndex]:
    """Connect as the owner, and create the index table if it does not exist yet."""
    owner = create_engine(settings.database_url, connect_args={"connect_timeout": 5})
    store_engine = PGEngine.from_connection_string(settings.database_url)
    try:
        yield SchemaIndex(
            owner,
            store_engine,
            embeddings or LocalEmbeddings(settings.model_cache_dir),
            schema=schema,
        )
    finally:
        store_engine._run_as_sync(store_engine.close())
        owner.dispose()
