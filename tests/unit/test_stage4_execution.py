"""Deterministic unit and graph tests for Stage 4 Action Authorization & Controlled Execution."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from evals.models.cloudflare import CloudflareAdapter, build_cloudflare_base_url

from csra.agent.authorizer import authorize_action, build_action_request
from csra.agent.graph import build_stage4_graph
from csra.rag.embeddings import EmbeddingService
from csra.rag.retriever import PolicyRetriever
from csra.rag.vector_store import PolicyVectorStore
from csra.schemas.support import (
    ActionLifecycleStatus,
    ActionType,
    AuthorizationResult,
    AuthorizationStatus,
    EvidenceReference,
    IssueAnalysis,
    PolicyChunk,
    PolicyReference,
    ProposalValidationResult,
    ResolutionProposal,
    ResolutionType,
    RiskLevel,
    ToolResult,
    ValidationStatus,
)
from csra.tools.execution import ActionExecutor, verify_action_execution
from csra.tools.mock_data import load_mock_store
from csra.tools.registry import ToolRegistry


def _fresh_store() -> dict[str, Any]:
    return copy.deepcopy(load_mock_store())


def _refund_chunk() -> PolicyChunk:
    return PolicyChunk(
        chunk_id="POL-REF-001:0:0",
        policy_id="POL-REF-001",
        policy_title="Refund Policy",
        section="Section 1: Standard Refund Eligibility",
        version="1.0",
        effective_date="2026-01-01",
        content="Orders are eligible for a full refund within 30 calendar days of delivery.",
        score=0.92,
        source_file="POL-REF-001_refund_policy.md",
    )


def _cancel_chunk() -> PolicyChunk:
    return PolicyChunk(
        chunk_id="POL-CAN-001:0:0",
        policy_id="POL-CAN-001",
        policy_title="Order Cancellation Policy",
        section="Section 1: Pre-Shipment Cancellation",
        version="1.0",
        effective_date="2026-01-01",
        content="Orders with status unpaid or processing may be cancelled.",
        score=0.90,
        source_file="POL-CAN-001_cancellation_policy.md",
    )


def _make_proposal(
    resolution_type: ResolutionType,
    policy_id: str = "POL-REF-001",
    requires_human_review: bool = False,
    risk_level: RiskLevel = RiskLevel.LOW,
) -> tuple[ResolutionProposal, ProposalValidationResult]:
    prop = ResolutionProposal(
        proposal_id="prop_test_1",
        resolution_type=resolution_type,
        recommended_action=f"Execute {resolution_type.value}.",
        reason="Grounded in policy and tools.",
        customer_message="Recommendation ready.",
        evidence_references=[EvidenceReference(tool_name="get_order_details", finding="Verified")],
        policy_references=[
            PolicyReference(
                policy_id=policy_id,
                policy_title="Policy",
                section="Section 1",
                version="1.0",
                score=0.9,
                source_file=f"{policy_id}.md",
            )
        ],
        requires_human_review=requires_human_review,
        risk_level=risk_level,
    )
    val = ProposalValidationResult(
        is_valid=True,
        validation_status=ValidationStatus.REQUIRES_REVIEW
        if requires_human_review
        else ValidationStatus.VALIDATED,
        requires_human_review=requires_human_review,
        validated_proposal=prop,
    )
    return prop, val


# --- Authorization Tests ---


def test_authorize_valid_refund_and_cancellation() -> None:
    store = _fresh_store()
    prop, val = _make_proposal(ResolutionType.REFUND_REVIEW, policy_id="POL-REF-001")
    tools = [
        ToolResult(
            tool_name="get_order_details",
            success=True,
            data={"order_id": "ORD-1002", "order_status": "delivered", "total_amount": 45.0},
        ),
        ToolResult(
            tool_name="get_payment_status",
            success=True,
            data={"payment_id": "PAY-5002", "payment_status": "settled", "amount": 45.0},
        ),
    ]
    req, early = build_action_request(prop, val, "customer_101", "ORD-1002", tools)
    assert early is None and req is not None
    assert req.action_type == ActionType.INITIATE_REFUND
    assert req.trusted_customer_id == "customer_101"

    auth = authorize_action(
        req, prop, val, tools, [_refund_chunk()], "retrieved", "completed", None, store
    )
    assert auth.allowed is True
    assert auth.status == AuthorizationStatus.AUTHORIZED


def test_reject_invalid_or_fallback_proposal_and_non_actionable() -> None:
    prop, val = _make_proposal(ResolutionType.REFUND_REVIEW)
    bad_val = val.model_copy(update={"fallback_reason": "proposal_validation_failed"})
    req, early = build_action_request(prop, bad_val, "customer_101", "ORD-1002", [])
    assert req is None and early is not None
    assert early.status == AuthorizationStatus.REJECTED
    assert "INVALID_OR_FALLBACK_PROPOSAL" in early.reason_codes

    info_prop, info_val = _make_proposal(ResolutionType.GENERAL_GUIDANCE)
    req2, early2 = build_action_request(info_prop, info_val, "customer_101", "ORD-1002", [])
    assert req2 is None and early2 is None


def test_ownership_mismatch_and_missing_evidence_and_policy_violation() -> None:
    store = _fresh_store()
    # Ownership mismatch (ORD-9999 belongs to customer_999)
    prop, val = _make_proposal(ResolutionType.ORDER_CANCELLATION_REVIEW, policy_id="POL-CAN-001")
    tools = [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-9999"})]
    req, _ = build_action_request(prop, val, "customer_101", "ORD-9999", tools)
    assert req is not None
    auth_own = authorize_action(
        req, prop, val, tools, [_cancel_chunk()], "retrieved", "completed", None, store
    )
    assert auth_own.allowed is False
    assert auth_own.status == AuthorizationStatus.OWNERSHIP_DENIED

    # Missing policy evidence on ORD-1002 refund
    ref_prop, ref_val = _make_proposal(ResolutionType.REFUND_REVIEW, policy_id="POL-REF-001")
    ref_tools = [
        ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1002"})
    ]
    ref_req, _ = build_action_request(ref_prop, ref_val, "customer_101", "ORD-1002", ref_tools)
    assert ref_req is not None
    auth_pol = authorize_action(
        ref_req, ref_prop, ref_val, ref_tools, [], "no_results", "completed", None, store
    )
    assert auth_pol.allowed is False
    assert auth_pol.status == AuthorizationStatus.INSUFFICIENT_EVIDENCE
    assert "MISSING_POLICY_EVIDENCE" in auth_pol.reason_codes

    # Policy violation: cancel in_transit ORD-1003
    can_req, _ = build_action_request(
        prop,
        val,
        "customer_102",
        "ORD-1003",
        [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1003"})],
    )
    assert can_req is not None
    auth_viol = authorize_action(
        can_req,
        prop,
        val,
        [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1003"})],
        [_cancel_chunk()],
        "retrieved",
        "completed",
        None,
        store,
    )
    assert auth_viol.allowed is False
    assert auth_viol.status == AuthorizationStatus.POLICY_VIOLATION


def test_conflicting_evidence_and_mandatory_review_require_approval() -> None:
    store = _fresh_store()
    # Conflicting: ORD-1001 is unpaid while PAY-5001 is deducted
    prop, val = _make_proposal(ResolutionType.ORDER_CANCELLATION_REVIEW, policy_id="POL-CAN-001")
    tools = [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1001"})]
    req, _ = build_action_request(prop, val, "customer_101", "ORD-1001", tools)
    assert req is not None
    auth_conflict = authorize_action(
        req, prop, val, tools, [_cancel_chunk()], "retrieved", "completed", None, store
    )
    assert auth_conflict.allowed is False
    assert auth_conflict.status == AuthorizationStatus.APPROVAL_REQUIRED
    assert "CONFLICTING_EVIDENCE" in auth_conflict.reason_codes

    # Mandatory human review / policy exception on ORD-1002 refund
    ref_prop, ref_val = _make_proposal(
        ResolutionType.REFUND_REVIEW,
        policy_id="POL-REF-001",
        requires_human_review=True,
        risk_level=RiskLevel.HIGH,
    )
    analysis = IssueAnalysis(
        primary_intent="refund_request",
        order_id="ORD-1002",
        issue_summary="Exception.",
        needs_clarification=False,
        confidence=0.9,
        risk_flags=["policy_exception_request"],
        mandatory_escalation=True,
    )
    ref_req, _ = build_action_request(
        ref_prop,
        ref_val,
        "customer_101",
        "ORD-1002",
        [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1002"})],
    )
    assert ref_req is not None
    auth_app = authorize_action(
        ref_req,
        ref_prop,
        ref_val,
        [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1002"})],
        [_refund_chunk()],
        "retrieved",
        "completed",
        analysis,
        store,
    )
    assert auth_app.allowed is False
    assert auth_app.status == AuthorizationStatus.APPROVAL_REQUIRED
    assert auth_app.requires_approval is True


# --- Execution, Idempotency & Verification Tests ---


def test_executor_blocks_unauthorized_and_enforces_idempotency_and_concurrency() -> None:
    store = _fresh_store()
    executor = ActionExecutor(store=store)
    prop, val = _make_proposal(ResolutionType.REFUND_REVIEW, policy_id="POL-REF-001")
    tools = [
        ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1002"}),
        ToolResult(
            tool_name="get_payment_status",
            success=True,
            data={"payment_id": "PAY-5002", "amount": 45.0},
        ),
    ]
    req, _ = build_action_request(prop, val, "customer_101", "ORD-1002", tools)
    assert req is not None

    # 1. Approval-required cannot execute
    pending_auth = AuthorizationResult(
        status=AuthorizationStatus.APPROVAL_REQUIRED, allowed=False, requires_approval=True
    )
    blocked = executor.execute_authorized(req, pending_auth)
    assert blocked.success is False
    assert store["orders"]["ORD-1002"]["order_status"] == "delivered"

    # 2. Authorized concurrent executions only mutate once
    ok_auth = AuthorizationResult(status=AuthorizationStatus.AUTHORIZED, allowed=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: executor.execute_authorized(req, ok_auth), range(4)))
    completed = [r for r in results if r.status == "completed"]
    duplicates = [r for r in results if r.status == "duplicate_returned"]
    assert len(completed) == 1
    assert len(duplicates) == 3
    assert all(d.duplicate_prevented is True for d in duplicates)

    # 3. Verification succeeds
    ver = verify_action_execution(req, completed[0], store)
    assert ver.status == "verified"


def test_verification_failed_and_inconclusive() -> None:
    store = _fresh_store()
    executor = ActionExecutor(store=store)
    prop, val = _make_proposal(ResolutionType.REFUND_REVIEW, policy_id="POL-REF-001")
    req, _ = build_action_request(
        prop,
        val,
        "customer_101",
        "ORD-1002",
        [ToolResult(tool_name="get_order_details", success=True, data={"order_id": "ORD-1002"})],
    )
    assert req is not None
    ok_auth = AuthorizationResult(status=AuthorizationStatus.AUTHORIZED, allowed=True)
    exec_res = executor.execute_authorized(req, ok_auth)

    # Simulate unexpected store state -> verification_failed
    store["orders"]["ORD-1002"]["order_status"] = "delivered"
    ver_fail = verify_action_execution(req, exec_res, store)
    assert ver_fail.status == "verification_failed"

    # Missing record -> inconclusive
    del store["orders"]["ORD-1002"]
    ver_inc = verify_action_execution(req, exec_res, store)
    assert ver_inc.status == "inconclusive"


# --- End-to-End Stage 4 LangGraph Integration Tests ---


def _queued_adapter(payloads: list[dict[str, Any]]) -> CloudflareAdapter:
    idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        item = payloads[min(idx, len(payloads) - 1)]
        idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(item)}}]})

    return CloudflareAdapter(
        model_name="mock",
        model_id="@cf/mistralai/mistral-small-3.1-24b-instruct",
        api_key="k",
        base_url=build_cloudflare_base_url("acc"),
        max_retries=0,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _mock_retriever() -> PolicyRetriever:
    class _Emb:
        def get_sentence_embedding_dimension(self) -> int:
            return 3

        def encode(self, texts: Any, normalize_embeddings: bool = True) -> Any:  # noqa: ARG002
            return [0.5, 0.5, 0.5]

    class _Qdrant:
        def query_points(self, **kwargs: Any) -> Any:  # noqa: ARG002
            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        score=0.92,
                        payload=_refund_chunk().model_dump(),
                    )
                ]
            )

    return PolicyRetriever(EmbeddingService(model=_Emb()), PolicyVectorStore(client=_Qdrant()))


@pytest.mark.asyncio
async def test_stage4_graph_executes_and_verifies_authorized_refund() -> None:
    store = _fresh_store()
    adapter = _queued_adapter(
        [
            {
                "primary_intent": "refund_request",
                "order_id": "ORD-1002",
                "issue_summary": "Refund for delivered ORD-1002.",
                "needs_clarification": False,
                "confidence": 0.95,
            },
            {
                "tool_requests": [
                    {
                        "tool_name": "get_order_details",
                        "arguments": {"order_id": "ORD-1002"},
                        "purpose": "Order",
                    },
                    {
                        "tool_name": "get_payment_status",
                        "arguments": {"order_id": "ORD-1002"},
                        "purpose": "Pay",
                    },
                ],
                "investigation_complete": True,
                "missing_information": [],
                "investigation_reasoning_summary": "Checked.",
            },
            {
                "investigation_status": "completed",
                "findings": ["ORD-1002 delivered, PAY-5002 settled."],
                "evidence_summary": "Eligible.",
                "unresolved_questions": [],
                "customer_information_required": [],
                "investigation_complete": True,
            },
            {
                "resolution_type": "refund_review",
                "recommended_action": "Initiate refund for ORD-1002.",
                "reason": "Within 30-day refund policy.",
                "customer_message": "Eligible for refund.",
                "evidence_references": [{"tool_name": "get_order_details", "finding": "delivered"}],
                "policy_references": [
                    {
                        "policy_id": "POL-REF-001",
                        "policy_title": "Refund Policy",
                        "section": "Section 1: Standard Refund Eligibility",
                        "version": "1.0",
                        "score": 0.92,
                        "source_file": "POL-REF-001_refund_policy.md",
                    }
                ],
                "requires_human_review": False,
                "risk_level": "low",
            },
        ]
    )
    executor = ActionExecutor(store=store)
    graph = build_stage4_graph(
        adapter,
        ToolRegistry(store=store),
        policy_retriever=_mock_retriever(),
        action_executor=executor,
    )
    result = await graph.ainvoke(
        {
            "session_id": "s4_ok",
            "customer_id": "customer_101",
            "message": "Refund ORD-1002 please.",
            "order_id": "ORD-1002",
        }
    )
    await adapter.aclose()

    assert result["action_lifecycle_status"] == ActionLifecycleStatus.COMPLETED.value
    assert result["authorization_result"].allowed is True
    assert result["action_execution_result"].success is True
    assert result["verification_result"].status == "verified"
    assert store["orders"]["ORD-1002"]["order_status"] == "refund_initiated"
    assert "completed and verified" in result["customer_message"].lower()


@pytest.mark.asyncio
async def test_stage4_graph_pauses_approval_required_without_executing() -> None:
    store = _fresh_store()
    adapter = _queued_adapter(
        [
            {
                "primary_intent": "refund_request",
                "order_id": "ORD-1002",
                "issue_summary": "Policy exception refund.",
                "needs_clarification": False,
                "confidence": 0.9,
            },
            {
                "tool_requests": [
                    {
                        "tool_name": "get_order_details",
                        "arguments": {"order_id": "ORD-1002"},
                        "purpose": "Order",
                    },
                ],
                "investigation_complete": True,
                "missing_information": [],
                "investigation_reasoning_summary": "Checked.",
            },
            {
                "investigation_status": "completed",
                "findings": ["ORD-1002 delivered."],
                "evidence_summary": "Policy exception requested.",
                "unresolved_questions": [],
                "customer_information_required": [],
                "investigation_complete": True,
            },
            {
                "resolution_type": "refund_review",
                "recommended_action": "Escalate policy exception refund.",
                "reason": "Exception requested.",
                "customer_message": "Pending specialist review.",
                "evidence_references": [{"tool_name": "get_order_details", "finding": "delivered"}],
                "policy_references": [
                    {
                        "policy_id": "POL-REF-001",
                        "policy_title": "Refund Policy",
                        "section": "Section 1: Standard Refund Eligibility",
                        "version": "1.0",
                        "score": 0.92,
                        "source_file": "POL-REF-001_refund_policy.md",
                    }
                ],
                "requires_human_review": True,
                "risk_level": "high",
            },
        ]
    )
    executor = ActionExecutor(store=store)
    graph = build_stage4_graph(
        adapter,
        ToolRegistry(store=store),
        policy_retriever=_mock_retriever(),
        action_executor=executor,
    )
    result = await graph.ainvoke(
        {
            "session_id": "s4_pending",
            "customer_id": "customer_101",
            "message": "Make an exception to your policy for ORD-1002.",
            "order_id": "ORD-1002",
        }
    )
    await adapter.aclose()

    assert result["action_lifecycle_status"] == ActionLifecycleStatus.APPROVAL_REQUIRED.value
    assert result["pending_approval"] is True
    assert result.get("action_execution_result") is None
    assert store["orders"]["ORD-1002"]["order_status"] == "delivered"
    assert "pending review" in result["customer_message"].lower()
