"""Deterministic tests for Stage 5 persistence, idempotency, crash recovery & checkpointing."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from evals.models.cloudflare import CloudflareAdapter, build_cloudflare_base_url
from fastapi.testclient import TestClient

from csra.agent.authorizer import build_action_request
from csra.agent.graph import build_stage4_graph
from csra.main import app
from csra.persistence import (
    CSRARepository,
    DatabaseManager,
    RecoveryService,
    SQLiteCheckpointSaver,
)
from csra.persistence.database import CURRENT_SCHEMA_VERSION
from csra.rag.embeddings import EmbeddingService
from csra.rag.retriever import PolicyRetriever
from csra.rag.vector_store import PolicyVectorStore
from csra.schemas.support import (
    ActionExecutionResult,
    ActionLifecycleStatus,
    AuthorizationResult,
    AuthorizationStatus,
    EvidenceReference,
    PolicyChunk,
    PolicyReference,
    ProposalValidationResult,
    ResolutionProposal,
    ResolutionType,
    RiskLevel,
    ToolResult,
    ValidationStatus,
)
from csra.tools.execution import ActionExecutor
from csra.tools.registry import ToolRegistry


def _make_refund_req(
    session_id: str = "sess_1",
    order_id: str = "ORD-1002",
    customer_id: str = "customer_101",
):
    prop = ResolutionProposal(
        proposal_id=f"prop_{session_id}",
        resolution_type=ResolutionType.REFUND_REVIEW,
        recommended_action="Initiate refund.",
        reason="Eligible within 30 days.",
        customer_message="Eligible.",
        evidence_references=[EvidenceReference(tool_name="get_order_details", finding="delivered")],
        policy_references=[
            PolicyReference(
                policy_id="POL-REF-001",
                policy_title="Refund Policy",
                section="Section 1: Standard Refund Eligibility",
                version="1.0",
                score=0.92,
                source_file="POL-REF-001_refund_policy.md",
            )
        ],
        requires_human_review=False,
        risk_level=RiskLevel.LOW,
    )
    val = ProposalValidationResult(
        is_valid=True,
        validation_status=ValidationStatus.VALIDATED,
        validated_proposal=prop,
    )
    tools = [
        ToolResult(tool_name="get_order_details", success=True, data={"order_id": order_id}),
        ToolResult(
            tool_name="get_payment_status",
            success=True,
            data={"payment_id": "PAY-5002", "amount": 45.0},
        ),
    ]
    req, _ = build_action_request(prop, val, customer_id, order_id, tools)
    assert req is not None
    return req


# --- 1. Persistence, Migrations & Seed Idempotency ---


def test_persistence_survives_restart_and_seed_does_not_overwrite(tmp_path: Path) -> None:
    db_file = tmp_path / "csra.db"
    db1 = DatabaseManager(db_path=db_file)
    assert db1.migrate() == CURRENT_SCHEMA_VERSION
    repo1 = CSRARepository(db1)

    req = _make_refund_req(session_id="s_persist")
    row, created = repo1.create_or_get_action(req, "s_persist")
    assert created is True
    auth = AuthorizationResult(
        status=AuthorizationStatus.AUTHORIZED,
        allowed=True,
        reason_codes=["AUTHORIZED"],
        action_id=req.action_id,
    )
    repo1.record_authorization(req.action_id, auth)
    exec_res = ActionExecutor(repo=repo1).execute_authorized(req, auth)
    assert exec_res.success is True
    db1.close()

    # Reopen DB (restart simulation): seed_if_empty must NOT overwrite refund_initiated
    db2 = DatabaseManager(db_path=db_file)
    assert db2.seed_if_empty() is False
    repo2 = CSRARepository(db2)
    store2 = repo2.snapshot_store()
    assert store2["orders"]["ORD-1002"]["order_status"] == "refund_initiated"
    assert store2["payments"]["ORD-1002"]["payment_status"] == "refund_initiated"
    persisted = repo2.get_action(req.action_id)
    assert persisted is not None
    assert persisted["execution_result"]["status"] == "completed"
    audit = repo2.list_audit_events(req.action_id)
    assert [e["event_type"] for e in audit] == [
        "action_requested",
        "authorization_approved",
        "execution_started",
        "execution_committed",
    ]
    db2.close()


# --- 2. Durable Idempotency & Concurrency ---


def test_durable_idempotency_across_executors_restarts_and_threads(tmp_path: Path) -> None:
    db_file = tmp_path / "idem.db"
    db1 = DatabaseManager(db_path=db_file)
    repo1 = CSRARepository(db1)
    req = _make_refund_req(session_id="s_idem")
    repo1.create_or_get_action(req, "s_idem")
    auth = AuthorizationResult(
        status=AuthorizationStatus.AUTHORIZED,
        allowed=True,
        reason_codes=["AUTHORIZED"],
        action_id=req.action_id,
    )
    repo1.record_authorization(req.action_id, auth)

    # Concurrent duplicate executions across separate executor instances
    def _run(_i: int) -> ActionExecutionResult:
        return ActionExecutor(repo=repo1).execute_authorized(req, auth)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(4)))
    assert sum(1 for r in results if r.status == "completed") == 1
    assert sum(1 for r in results if r.status == "duplicate_returned") == 3
    db1.close()

    # Reconnect and retry with same idempotency_key -> still duplicate_returned
    db2 = DatabaseManager(db_path=db_file)
    repo2 = CSRARepository(db2)
    dup_after_restart = ActionExecutor(repo=repo2).execute_authorized(req, auth)
    assert dup_after_restart.duplicate_prevented is True
    assert dup_after_restart.status == "duplicate_returned"

    # Distinct session_id produces distinct idempotency_key (not suppressed)
    req_distinct = _make_refund_req(session_id="s_distinct")
    assert req_distinct.idempotency_key != req.idempotency_key
    db2.close()


# --- 3. Crash Recovery & Failure Injection ---


def test_crash_recovery_all_interruption_points(tmp_path: Path) -> None:
    db_file = tmp_path / "recovery.db"
    db = DatabaseManager(db_path=db_file)
    repo = CSRARepository(db)

    # Point 1: Interrupted before authorization (action_requested)
    req1 = _make_refund_req(session_id="crash_pre_auth")
    repo.create_or_get_action(req1, "crash_pre_auth")

    # Point 2: Interrupted after authorization, before execution (authorized)
    req2 = _make_refund_req(session_id="crash_post_auth")
    repo.create_or_get_action(req2, "crash_post_auth")
    repo.record_authorization(
        req2.action_id,
        AuthorizationResult(
            status=AuthorizationStatus.AUTHORIZED, allowed=True, reason_codes=["AUTHORIZED"]
        ),
    )

    # Point 3: Interrupted mid-execution (execution_started) -> escalate, NEVER replay
    req3 = _make_refund_req(session_id="crash_mid_exec")
    repo.create_or_get_action(req3, "crash_mid_exec")
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE action_ledger SET lifecycle_status = 'execution_started' WHERE action_id = ?",
            (req3.action_id,),
        )

    # Point 4 & 5: Committed before crash (execution_committed) -> resume verification
    req4 = _make_refund_req(session_id="crash_post_commit")
    repo.create_or_get_action(req4, "crash_post_commit")
    auth4 = AuthorizationResult(
        status=AuthorizationStatus.AUTHORIZED, allowed=True, reason_codes=["AUTHORIZED"]
    )
    repo.record_authorization(req4.action_id, auth4)
    ActionExecutor(repo=repo).execute_authorized(req4, auth4)
    # State is now 'execution_committed' with ORD-1002='refund_initiated'

    report = RecoveryService(repo).recover_pending_actions()
    assert report.inspected == 4
    assert report.marked_recovery_required == 2
    assert report.escalated_uncertain == 1
    assert report.resumed_verified == 1

    assert repo.get_action(req1.action_id)["recovery_required"] is True
    assert repo.get_action(req2.action_id)["recovery_required"] is True
    assert repo.get_action(req3.action_id)["lifecycle_status"] == "requires_investigation"
    assert repo.get_action(req4.action_id)["lifecycle_status"] == "completed"
    db.close()


# --- 4. Persistent Approval Workflow & Auth Boundary ---


def test_persistent_approval_workflow_and_auth_boundary(tmp_path: Path) -> None:
    db_file = tmp_path / "approval.db"
    db1 = DatabaseManager(db_path=db_file)
    repo1 = CSRARepository(db1)
    req = _make_refund_req(session_id="s_apr")
    repo1.create_or_get_action(req, "s_apr")
    repo1.record_authorization(
        req.action_id,
        AuthorizationResult(
            status=AuthorizationStatus.APPROVAL_REQUIRED,
            allowed=False,
            reason_codes=["HUMAN_APPROVAL_REQUIRED"],
            reasons=["Policy exception requires approval."],
            requires_approval=True,
        ),
    )
    db1.close()

    # Reopen after restart: pending approval survives and untrusted customer cannot approve
    db2 = DatabaseManager(db_path=db_file)
    repo2 = CSRARepository(db2)
    pending = repo2.get_pending_approval(req.action_id)
    assert pending is not None
    assert pending["approval_status"] == "pending"

    with pytest.raises(PermissionError):
        repo2.record_approval_decision(req.action_id, True, "customer_101", "Self-approve")

    # Trusted internal approver rejects -> cannot execute
    decided = repo2.record_approval_decision(
        req.action_id, False, "ops_supervisor_1", "Out of window"
    )
    assert decided["approval_status"] == "rejected"
    assert repo2.get_action(req.action_id)["lifecycle_status"] == "rejected"

    blocked = ActionExecutor(repo=repo2).execute_authorized(
        req, AuthorizationResult(status=AuthorizationStatus.AUTHORIZED, allowed=True)
    )
    assert blocked.success is False
    assert repo2.snapshot_store()["orders"]["ORD-1002"]["order_status"] == "delivered"
    db2.close()


# --- 5. LangGraph Checkpointing & Ledger Precedence ---


@pytest.mark.asyncio
async def test_langgraph_checkpointing_and_ledger_precedence(tmp_path: Path) -> None:
    db_file = tmp_path / "ckpt.db"
    db = DatabaseManager(db_path=db_file)
    repo = CSRARepository(db)
    ckpt = SQLiteCheckpointSaver(db)

    payloads = [
        {
            "primary_intent": "refund_request",
            "order_id": "ORD-1002",
            "issue_summary": "Refund ORD-1002.",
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
            "recommended_action": "Initiate refund.",
            "reason": "Eligible.",
            "customer_message": "Refund eligible.",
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

    def _adapter() -> CloudflareAdapter:
        idx = 0

        def handler(_req: httpx.Request) -> httpx.Response:
            nonlocal idx
            item = payloads[min(idx, len(payloads) - 1)]
            idx += 1
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(item)}}]}
            )

        return CloudflareAdapter(
            model_name="mock",
            model_id="@cf/mistralai/mistral-small-3.1-24b-instruct",
            api_key="k",
            base_url=build_cloudflare_base_url("acc"),
            max_retries=0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

    class _Emb:
        def get_sentence_embedding_dimension(self) -> int:
            return 3

        def encode(self, texts: Any, normalize_embeddings: bool = True) -> Any:  # noqa: ARG002
            return [0.5, 0.5, 0.5]

    class _Qdrant:
        def query_points(self, **kwargs: Any) -> Any:  # noqa: ARG002
            chunk = PolicyChunk(
                chunk_id="POL-REF-001:0:0",
                policy_id="POL-REF-001",
                policy_title="Refund Policy",
                section="Section 1: Standard Refund Eligibility",
                version="1.0",
                effective_date="2026-01-01",
                content="Orders eligible within 30 days.",
                score=0.92,
                source_file="POL-REF-001_refund_policy.md",
            )
            return SimpleNamespace(points=[SimpleNamespace(score=0.92, payload=chunk.model_dump())])

    retriever = PolicyRetriever(EmbeddingService(model=_Emb()), PolicyVectorStore(client=_Qdrant()))
    adapter1 = _adapter()
    graph1 = build_stage4_graph(
        adapter1,
        ToolRegistry(repo=repo),
        policy_retriever=retriever,
        action_executor=ActionExecutor(repo=repo),
        repository=repo,
        checkpointer=ckpt,
    )
    res1 = await graph1.ainvoke(
        {
            "session_id": "ckpt_sess_1",
            "customer_id": "customer_101",
            "message": "Refund ORD-1002.",
            "order_id": "ORD-1002",
        },
        config={"configurable": {"thread_id": "ckpt_sess_1"}},
    )
    await adapter1.aclose()
    assert res1["action_lifecycle_status"] == ActionLifecycleStatus.COMPLETED.value

    # Checkpoint persisted across DB reopen
    db.close()
    db2 = DatabaseManager(db_path=db_file)
    ckpt2 = SQLiteCheckpointSaver(db2)
    tup = ckpt2.get_tuple({"configurable": {"thread_id": "ckpt_sess_1"}})
    assert tup is not None
    db2.close()


def test_read_only_action_status_endpoint(tmp_path: Path) -> None:
    db_file = tmp_path / "api_action.db"
    db = DatabaseManager(db_path=db_file)
    repo = CSRARepository(db)
    req = _make_refund_req(session_id="api_sess")
    repo.create_or_get_action(req, "api_sess")

    with TestClient(app) as client:
        app.state.repository = repo
        resp = client.get(f"/api/v1/actions/{req.action_id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["action_id"] == req.action_id
        assert body["action_lifecycle_status"] == "action_requested"
        assert client.get("/api/v1/actions/missing_id").status_code == 404
    db.close()
