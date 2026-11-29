"""Dedicated policy retrieval service and deterministic query builder."""

from __future__ import annotations

import logging
import time

from csra.rag.embeddings import EmbeddingError, EmbeddingService
from csra.rag.vector_store import PolicyVectorStore, VectorStoreError
from csra.schemas.support import IssueAnalysis, PolicyChunk, PolicyRetrievalResult, ToolResult
from csra.utils.config import get_settings

logger = logging.getLogger(__name__)


def build_policy_query(
    message: str,
    analysis: IssueAnalysis,
    tool_results: list[ToolResult],
) -> str:
    """Construct a concise deterministic retrieval query from issue analysis and tool evidence."""
    parts: list[str] = [
        f"Intent: {analysis.primary_intent}",
        f"Summary: {analysis.issue_summary}",
    ]
    if analysis.secondary_intents:
        parts.append(f"Secondary intents: {', '.join(analysis.secondary_intents)}")
    if analysis.extracted_entities:
        entities_str = ", ".join(f"{k}={v}" for k, v in analysis.extracted_entities.items())
        parts.append(f"Entities: {entities_str}")

    status_hints: list[str] = []
    for res in tool_results:
        if not res.success or not res.data:
            continue
        for key in ("order_status", "payment_status", "shipment_status", "delivery_exception"):
            if res.data.get(key):
                status_hints.append(f"{key}={res.data[key]}")
    if status_hints:
        parts.append(f"Observed statuses: {', '.join(status_hints)}")

    parts.append(f"Customer message: {message[:300]}")
    return " | ".join(parts)


class PolicyRetriever:
    """Retrieves relevant policy chunks from Qdrant using local embeddings."""

    def __init__(
        self,
        embedder: EmbeddingService,
        vector_store: PolicyVectorStore,
        top_k: int = 4,
        min_score: float = 0.25,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(self, query: str) -> PolicyRetrievalResult:
        """Embed the query, search Qdrant, deduplicate chunks, and return PolicyRetrievalResult."""
        start = time.perf_counter()
        if not query.strip():
            return PolicyRetrievalResult(query=query, status="skipped", chunks=[])

        try:
            query_vec = self.embedder.embed_query(query)
            raw_chunks = self.vector_store.search(
                query_vector=query_vec,
                top_k=self.top_k,
                min_score=self.min_score,
            )
        except (EmbeddingError, VectorStoreError) as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.warning("Policy retrieval failed (duration_ms=%.2f): %s", duration_ms, exc)
            return PolicyRetrievalResult(
                query=query,
                status="failed",
                chunks=[],
                error=str(exc),
            )

        # Deduplicate by chunk_id while preserving score order
        seen: set[str] = set()
        deduped: list[PolicyChunk] = []
        for chunk in raw_chunks:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                deduped.append(chunk)

        duration_ms = (time.perf_counter() - start) * 1000.0
        status = "retrieved" if deduped else "no_results"
        logger.info(
            "Policy retrieval completed: status=%s chunks=%d duration_ms=%.2f",
            status,
            len(deduped),
            duration_ms,
        )
        return PolicyRetrievalResult(query=query, status=status, chunks=deduped)


def get_policy_retriever() -> PolicyRetriever:
    """Create a default PolicyRetriever from centralized application settings."""
    settings = get_settings()
    embedder = EmbeddingService(model_name=settings.embedding_model_name)
    store = PolicyVectorStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection_name,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
    )
    return PolicyRetriever(
        embedder=embedder,
        vector_store=store,
        top_k=settings.rag_top_k,
        min_score=settings.rag_min_score,
    )
