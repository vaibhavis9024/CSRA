"""Qdrant vector store wrapper for policy chunk storage and retrieval."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from csra.schemas.support import PolicyChunk

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when Qdrant connection, indexing, or search fails."""


def _point_uuid(chunk_id: str) -> str:
    """Generate a deterministic UUID5 from chunk_id for idempotent upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class PolicyVectorStore:
    """Manages a Qdrant collection for CSRA policy chunks."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "csra_policies",
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.api_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                self._client = QdrantClient(url=self.url, api_key=self.api_key, timeout=10.0)
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"Failed to initialize Qdrant client: {exc}") from exc
        return self._client

    def ensure_collection(self, vector_size: int) -> None:
        """Create the policy collection if it does not already exist."""
        client = self._get_client()
        try:
            if not client.collection_exists(self.collection_name):
                logger.info(
                    "Creating Qdrant collection '%s' (dim=%d)", self.collection_name, vector_size
                )
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Qdrant collection initialization failed: {exc}") from exc

    def reset_collection(self, vector_size: int) -> None:
        """Explicitly delete and recreate the policy collection for clean reindexing."""
        client = self._get_client()
        try:
            if client.collection_exists(self.collection_name):
                logger.info("Deleting Qdrant collection '%s' for reindex", self.collection_name)
                client.delete_collection(self.collection_name)
            self.ensure_collection(vector_size)
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Qdrant collection reset failed: {exc}") from exc

    def upsert_chunks(self, chunks: list[PolicyChunk], vectors: list[list[float]]) -> int:
        """Upsert policy chunks with metadata payloads into Qdrant."""
        if len(chunks) != len(vectors):
            raise VectorStoreError("Chunks and vectors length mismatch.")
        if not chunks:
            return 0

        client = self._get_client()
        points = [
            PointStruct(
                id=_point_uuid(chunk.chunk_id),
                vector=vec,
                payload=chunk.model_dump(exclude={"score"}),
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        try:
            client.upsert(collection_name=self.collection_name, points=points)
            return len(points)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc

    def search(
        self,
        query_vector: list[float],
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[PolicyChunk]:
        """Search Qdrant for the top_k most relevant policy chunks."""
        client = self._get_client()
        try:
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            hits = getattr(response, "points", response)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        results: list[PolicyChunk] = []
        for hit in hits:
            score = float(getattr(hit, "score", 0.0) or 0.0)
            if score < min_score:
                continue
            payload = getattr(hit, "payload", None)
            if not isinstance(payload, dict):
                logger.warning("Skipping Qdrant hit with missing/malformed payload")
                continue
            try:
                chunk = PolicyChunk.model_validate({**payload, "score": round(score, 4)})
                results.append(chunk)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping malformed policy payload: %s", exc)
        return results
