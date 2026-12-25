"""The small embedding model behind schema search. It runs locally, without an API key.

It is downloaded on first use, and loaded only when it is needed.
"""

from functools import cached_property
from pathlib import Path

from langchain_core.embeddings import Embeddings

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_SIZE = 384


class ModelUnavailable(Exception):
    """The model could not be downloaded or loaded."""


class LocalEmbeddings(Embeddings):
    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir

    @cached_property
    def _model(self):
        try:
            from fastembed import TextEmbedding

            return TextEmbedding(EMBEDDING_MODEL, cache_dir=str(self._cache_dir))
        except Exception as error:
            raise ModelUnavailable(EMBEDDING_MODEL) from error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()
