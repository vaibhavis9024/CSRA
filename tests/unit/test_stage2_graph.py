"""Unit tests for Stage 2 LangGraph policy retrieval and evidence grounding."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from csra.agent.graph import build_stage1_graph
from csra.rag.embeddings import EmbeddingService
from csra.rag.retriever import PolicyRetriever
from csra.rag.vector_store import PolicyVectorStore
from csra.tools.registry import ToolRegistry
from evals.models.cloudflare import CloudflareAdapter, build_cloudflare_base_url


class _FakeEmb:
    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: Any, normalize_embeddings: bool = True) -> Any:  # noqa: ARG002
        return [0.5, 0.5, 0.5]


class _FakeQdrant:
    def __init__(self, hits: list[Any] | None = None, fail: bool = False) -> None:
        self.hits = hits or []
        self.fail = fail

    def query_points(self, **kwargs: Any) -> Any:  # noqa: ARG002
        if self.fail:
            raise RuntimeError("Qdrant down")
        return SimpleNamespace(points=self.hits)


def _queued_adapter(responses: list[dict[str, Any]]) -> CloudflareAdapter:
    idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return CloudflareAdapter(
        model_name="mock-mistral",
        model_id="@cf/mistralai/mistral-small-3.1-24b-instruct",
        api_key="test-key",
        base_url=build_cloudflare_base_url("test-acc"),
        max_retries=0,
        client=client,
    )


@pytest.mark.asyncio
async def test_stage2_retrieves_payment_policy_and_cites_it() -> None:
    adapter = _queued_adapter([
        {
            "primary_intent": "payment_issue",
            "order_id": "ORD-1001",
            "issue_summary": "Payment deducted while order is unpaid.",
            "needs_clarification": False,
            "confidence": 0.95,
        },
        {
            "tool_requests": [
                {"tool_name": "get_payment_status", "arguments": {"order_id": "ORD-1001"}, "purpose": "Check payment"}
            ],
            "investigation_complete": True,
            "missing_information": [],
            "investigation_reasoning_summary": "Check payment.",
        },
        {
            "investigation_status": "completed",
            "findings": ["Payment PAY-5001 is deducted for ORD-1001."],
            "evidence_summary": "Verified: payment deducted. Policy [POL-PAY-001, Section 1] requires reconciliation.",
            "unresolved_questions": [],
            "customer_information_required": [],
            "investigation_complete": True,
        },
    ])
    hit = SimpleNamespace(
        score=0.91,
        payload={
            "chunk_id": "POL-PAY-001:0:0",
            "policy_id": "POL-PAY-001",
            "policy_title": "Payment Reconciliation Policy",
            "section": "Section 1: Payment Deducted but Order Unpaid",
            "version": "1.0",
            "effective_date": "2026-01-01",
            "content": "Flag mismatch for payment reconciliation.",
            "source_file": "POL-PAY-001_payment_reconciliation.md",
        },
    )
    retriever = PolicyRetriever(EmbeddingService(model=_FakeEmb()), PolicyVectorStore(client=_FakeQdrant([hit])))
    graph = build_stage1_graph(adapter, ToolRegistry(), policy_retriever=retriever)
    result = await graph.ainvoke({
        "session_id": "s_rag_1",
        "customer_id": "customer_101",
        "message": "My payment was deducted for ORD-1001.",
        "order_id": "ORD-1001",
    })
    await adapter.aclose()

    assert result["policy_retrieval_status"] == "retrieved"
    assert len(result["retrieved_policy_chunks"]) == 1
    assert "POL-PAY-001" in result["grounded_summary"]


@pytest.mark.asyncio
async def test_stage2_continues_when_policy_store_unavailable() -> None:
    adapter = _queued_adapter([
        {
            "primary_intent": "delivery_issue",
            "order_id": "ORD-1003",
            "issue_summary": "Delivery delayed.",
            "needs_clarification": False,
            "confidence": 0.9,
        },
        {
            "tool_requests": [
                {"tool_name": "get_delivery_status", "arguments": {"order_id": "ORD-1003"}, "purpose": "Check delivery"}
            ],
            "investigation_complete": True,
            "missing_information": [],
            "investigation_reasoning_summary": "Check delivery.",
        },
        {
            "investigation_status": "completed",
            "findings": ["Shipment TRK-3003 delayed due to weather_delay."],
            "evidence_summary": "Verified: weather_delay. Policy evidence was unavailable.",
            "unresolved_questions": [],
            "customer_information_required": [],
            "investigation_complete": True,
        },
    ])
    retriever = PolicyRetriever(EmbeddingService(model=_FakeEmb()), PolicyVectorStore(client=_FakeQdrant(fail=True)))
    graph = build_stage1_graph(adapter, ToolRegistry(), policy_retriever=retriever)
    result = await graph.ainvoke({
        "session_id": "s_rag_fail",
        "customer_id": "customer_102",
        "message": "Where is ORD-1003?",
        "order_id": "ORD-1003",
    })
    await adapter.aclose()

    assert result["investigation_status"] == "completed"
    assert result["policy_retrieval_status"] == "failed"
    assert result["retrieved_policy_chunks"] == []
