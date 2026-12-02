"""Unit tests for Stage 3 LangGraph proposal generation and validation."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from csra.agent.graph import build_stage3_graph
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


def _queued_adapter(responses: list[dict[str, Any] | int]) -> CloudflareAdapter:
    idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        item = responses[min(idx, len(responses) - 1)]
        idx += 1
        if isinstance(item, int):
            return httpx.Response(item, text="Provider error")
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(item)}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return CloudflareAdapter(
        model_name="mock-mistral",
        model_id="@cf/mistralai/mistral-small-3.1-24b-instruct",
        api_key="test-key",
        base_url=build_cloudflare_base_url("test-acc"),
        max_retries=0,
        client=client,
    )


def _pay_hit() -> Any:
    return SimpleNamespace(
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


@pytest.mark.asyncio
async def test_stage3_valid_payment_reconciliation_proposal() -> None:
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
            "evidence_summary": "Verified: payment deducted.",
            "unresolved_questions": [],
            "customer_information_required": [],
            "investigation_complete": True,
        },
        {
            "resolution_type": "payment_reconciliation",
            "recommended_action": "Submit ORD-1001 for payment reconciliation.",
            "reason": "Payment is deducted while order is unpaid.",
            "customer_message": "Your payment shows as deducted; I recommend payment reconciliation.",
            "required_information": [],
            "evidence_references": [{"tool_name": "get_payment_status", "finding": "Payment deducted"}],
            "policy_references": [
                {
                    "policy_id": "POL-PAY-001",
                    "policy_title": "Payment Reconciliation Policy",
                    "section": "Section 1: Payment Deducted but Order Unpaid",
                    "version": "1.0",
                    "score": 0.91,
                    "source_file": "POL-PAY-001_payment_reconciliation.md",
                }
            ],
            "requires_human_review": False,
            "risk_level": "low",
        },
    ])
    retriever = PolicyRetriever(EmbeddingService(model=_FakeEmb()), PolicyVectorStore(client=_FakeQdrant([_pay_hit()])))
    graph = build_stage3_graph(adapter, ToolRegistry(), policy_retriever=retriever)
    result = await graph.ainvoke({
        "session_id": "s3_ok",
        "customer_id": "customer_101",
        "message": "My payment was deducted for ORD-1001.",
        "order_id": "ORD-1001",
    })
    await adapter.aclose()

    assert result["proposal_status"] == "validated"
    assert result["resolution_proposal"].resolution_type.value == "payment_reconciliation"
    assert result["requires_human_review"] is False


@pytest.mark.asyncio
async def test_stage3_rejects_fabricated_policy_and_falls_back_safely() -> None:
    adapter = _queued_adapter([
        {
            "primary_intent": "payment_issue",
            "order_id": "ORD-1001",
            "issue_summary": "Payment issue.",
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
            "findings": ["Payment deducted."],
            "evidence_summary": "Payment deducted.",
            "unresolved_questions": [],
            "customer_information_required": [],
            "investigation_complete": True,
        },
        {
            "resolution_type": "refund_review",
            "recommended_action": "Approve refund.",
            "reason": "Fake policy.",
            "customer_message": "Your refund has been processed.",
            "evidence_references": [],
            "policy_references": [
                {
                    "policy_id": "POL-FAKE-999",
                    "policy_title": "Fake",
                    "section": "Fake",
                    "version": "1.0",
                    "score": 0.5,
                    "source_file": "fake.md",
                }
            ],
            "requires_human_review": False,
            "risk_level": "low",
        },
    ])
    retriever = PolicyRetriever(EmbeddingService(model=_FakeEmb()), PolicyVectorStore(client=_FakeQdrant([_pay_hit()])))
    graph = build_stage3_graph(adapter, ToolRegistry(), policy_retriever=retriever)
    result = await graph.ainvoke({
        "session_id": "s3_rej",
        "customer_id": "customer_101",
        "message": "Refund ORD-1001.",
        "order_id": "ORD-1001",
    })
    await adapter.aclose()

    assert result["proposal_status"] == "requires_review"
    assert result["resolution_proposal"] is not None
    assert result["resolution_proposal"].resolution_type.value == "human_escalation"
    assert result["fallback_reason"] == "proposal_validation_failed"
    assert result["repair_attempts"] == 1
    assert result["requires_human_review"] is True
    assert "support specialist" in result["customer_message"].lower()


@pytest.mark.asyncio
async def test_stage3_clarification_path_builds_info_request() -> None:
    adapter = _queued_adapter([
        {
            "primary_intent": "unknown_or_ambiguous",
            "issue_summary": "Vague request.",
            "missing_information": ["order_id"],
            "needs_clarification": True,
            "confidence": 0.8,
        }
    ])
    graph = build_stage3_graph(adapter, ToolRegistry())
    result = await graph.ainvoke({
        "session_id": "s3_clar",
        "customer_id": "customer_101",
        "message": "Help me with my order.",
    })
    await adapter.aclose()

    assert result["proposal_status"] == "needs_information"
    assert result["resolution_proposal"].resolution_type.value == "customer_information_required"
    assert result["requires_human_review"] is False


@pytest.mark.asyncio
async def test_stage3_proposal_llm_failure_handled_safely() -> None:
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
            "findings": ["Weather delay."],
            "evidence_summary": "Weather delay.",
            "unresolved_questions": [],
            "customer_information_required": [],
            "investigation_complete": True,
        },
        503,
    ])
    graph = build_stage3_graph(adapter, ToolRegistry())
    result = await graph.ainvoke({
        "session_id": "s3_err",
        "customer_id": "customer_102",
        "message": "Where is ORD-1003?",
        "order_id": "ORD-1003",
    })
    await adapter.aclose()

    assert result["proposal_status"] == "requires_review"
    assert result["resolution_proposal"] is not None
    assert result["resolution_proposal"].resolution_type.value == "human_escalation"
    assert result["fallback_reason"] == "proposal_validation_failed"
    assert result["requires_human_review"] is True

