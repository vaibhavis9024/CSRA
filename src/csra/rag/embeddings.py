"""Local embedding generation service using sentence-transformers."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding model initialization or inference fails."""


class EmbeddingService:
    """Thin lazy-loaded wrapper around SentenceTransformer for documents and queries."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", model: Any | None = None) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # noqa: BLE001
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        """Return vector dimension of the loaded embedding model."""
        model = self._get_model()
        dim = model.get_sentence_embedding_dimension()
        if not isinstance(dim, int) or dim <= 0:
            raise EmbeddingError(f"Invalid embedding dimension returned: {dim}")
        return dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embeddings for a batch of document chunks."""
        if not texts:
            return []
        try:
            model = self._get_model()
            vectors = model.encode(texts, normalize_embeddings=True)
            return [list(map(float, vec)) for vec in vectors]
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Document embedding failed: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for a single search query."""
        if not query.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        try:
            model = self._get_model()
            vec = model.encode(query, normalize_embeddings=True)
            return list(map(float, vec))
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Query embedding failed: {exc}") from exc
