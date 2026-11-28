"""Unit tests for Stage 2 policy ingestion, embeddings, vector store, and retriever."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from csra.rag.embeddings import EmbeddingError, EmbeddingService
from csra.rag.ingestion import ingest_policies, load_and_chunk_policies, parse_policy_document
from csra.rag.retriever import PolicyRetriever, build_policy_query
from csra.rag.vector_store import PolicyVectorStore, VectorStoreError
from csra.schemas.support import IssueAnalysis, ToolResult


class FakeEmbeddingModel:
    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: Any, normalize_embeddings: bool = True) -> Any:  # noqa: ARG002
        if isinstance(texts, str):
            return [0.5, 0.5, 0.5]
        return [[0.5, 0.5, 0.5] for _ in texts]


class FakeQdrantClient:
    def __init__(self, fail_search: bool = False) -> None:
        self.collections: set[str] = set()
        self.points: list[Any] = []
        self.fail_search = fail_search
        self.hits: list[Any] = []

    def collection_exists(self, name: str) -> bool:
        return name in self.collections

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:  # noqa: ARG002
        self.collections.add(collection_name)

    def delete_collection(self, collection_name: str) -> None:
        self.collections.discard(collection_name)
        self.points.clear()

    def upsert(self, collection_name: str, points: list[Any]) -> None:  # noqa: ARG002
        self.points.extend(points)

    def query_points(self, **kwargs: Any) -> Any:  # noqa: ARG002
        if self.fail_search:
            raise RuntimeError("Qdrant connection refused")
        return SimpleNamespace(points=self.hits)


def test_load_and_chunk_all_7_policies() -> None:
    docs, chunks = load_and_chunk_policies("data/knowledge_base", chunk_size=500, chunk_overlap=80)
    assert len(docs) == 7
    assert len(chunks) >= 14
    for c in chunks:
        assert c.policy_id.startswith("POL-")
        assert c.section
        assert c.source_file.endswith(".md")


def test_parse_malformed_or_empty_policy_fails(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty"):
        parse_policy_document(empty_file)

    bad_file = tmp_path / "bad.md"
    bad_file.write_text("# No frontmatter\nJust text", encoding="utf-8")
    with pytest.raises(ValueError, match="frontmatter"):
        parse_policy_document(bad_file)


def test_embedding_service_dimensions_and_errors() -> None:
    svc = EmbeddingService(model=FakeEmbeddingModel())
    assert svc.dimension == 3
    assert svc.embed_documents(["hello"]) == [[0.5, 0.5, 0.5]]
    assert svc.embed_query("query") == [0.5, 0.5, 0.5]
    with pytest.raises(EmbeddingError):
        svc.embed_query("   ")


def test_repeatable_ingestion_and_reindex() -> None:
    qdrant = FakeQdrantClient()
    store = PolicyVectorStore(client=qdrant)
    emb = EmbeddingService(model=FakeEmbeddingModel())

    stats1 = ingest_policies("data/knowledge_base", embedder=emb, vector_store=store, reindex=False)
    stats2 = ingest_policies("data/knowledge_base", embedder=emb, vector_store=store, reindex=True)
    assert stats1["documents"] == 7
    assert stats2["upserted"] == stats1["chunks"]
    assert store.ensure_collection(3) is None


def test_vector_store_search_filters_low_score_and_malformed_payloads() -> None:
    qdrant = FakeQdrantClient()
    qdrant.hits = [
        SimpleNamespace(
            score=0.88,
            payload={
                "chunk_id": "POL-PAY-001:0:0",
                "policy_id": "POL-PAY-001",
                "policy_title": "Payment Reconciliation Policy",
                "section": "Section 1: Payment Deducted but Order Unpaid",
                "version": "1.0",
                "effective_date": "2026-01-01",
                "content": "Flag mismatch for reconciliation.",
                "source_file": "POL-PAY-001_payment_reconciliation.md",
            },
        ),
        SimpleNamespace(score=0.10, payload={"chunk_id": "low"}),  # below min_score
        SimpleNamespace(score=0.90, payload={"broken": "payload"}),  # malformed
    ]
    store = PolicyVectorStore(client=qdrant)
    results = store.search([0.5, 0.5, 0.5], top_k=4, min_score=0.25)
    assert len(results) == 1
    assert results[0].policy_id == "POL-PAY-001"


def test_retriever_handles_dedup_empty_and_store_failure() -> None:
    qdrant = FakeQdrantClient()
    hit = SimpleNamespace(
        score=0.85,
        payload={
            "chunk_id": "POL-DEL-001:1:0",
            "policy_id": "POL-DEL-001",
            "policy_title": "Delivery Policy",
            "section": "Section 2: Weather and Carrier Delays",
            "version": "1.0",
            "effective_date": "2026-01-01",
            "content": "Allow 48 hours past revised ETA.",
            "source_file": "POL-DEL-001_delivery_policy.md",
        },
    )
    qdrant.hits = [hit, hit]  # duplicate chunk_id
    retriever = PolicyRetriever(EmbeddingService(model=FakeEmbeddingModel()), PolicyVectorStore(client=qdrant))
    res = retriever.retrieve("delayed weather delivery")
    assert res.status == "retrieved"
    assert len(res.chunks) == 1

    qdrant.hits = []
    assert retriever.retrieve("unknown topic").status == "no_results"

    failing = PolicyRetriever(
        EmbeddingService(model=FakeEmbeddingModel()),
        PolicyVectorStore(client=FakeQdrantClient(fail_search=True)),
    )
    err_res = failing.retrieve("payment")
    assert err_res.status == "failed"
    assert isinstance(err_res.error, str)


def test_build_policy_query_includes_findings() -> None:
    analysis = IssueAnalysis(
        primary_intent="payment_issue",
        issue_summary="Payment deducted but order unpaid.",
        extracted_entities={"order_id": "ORD-1001"},
        confidence=0.95,
    )
    tool_res = [
        ToolResult(
            tool_name="get_payment_status",
            success=True,
            data={"payment_status": "deducted", "order_id": "ORD-1001"},
        )
    ]
    q = build_policy_query("My payment was deducted.", analysis, tool_res)
    assert "payment_issue" in q
    assert "payment_status=deducted" in q
