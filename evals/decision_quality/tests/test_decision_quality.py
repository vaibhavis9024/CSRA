"""Deterministic unit and runner tests for Stage 3 decision quality evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from csra.rag.embeddings import EmbeddingService
from csra.rag.retriever import PolicyRetriever
from csra.rag.vector_store import PolicyVectorStore
from csra.schemas.support import (
    EvidenceReference,
    ProposalValidationResult,
    ResolutionProposal,
    ResolutionType,
    RiskLevel,
    ToolResult,
    ValidationStatus,
)
from evals.decision_quality.reporter import format_run_comparison, save_decision_run
from evals.decision_quality.runner import main as dq_cli_main
from evals.decision_quality.runner import parse_args, run_decision_evaluation
from evals.decision_quality.scoring import (
    DecisionCase,
    compute_decision_metrics,
    load_decision_cases,
    score_decision_case,
)
from evals.models.cloudflare import CloudflareAdapter, build_cloudflare_base_url


def test_decision_dataset_loads_30_unique_cases() -> None:
    cases = load_decision_cases("data/evals/csra_decision_cases.jsonl")
    assert len(cases) == 30
    cats = {c.category.value for c in cases}
    assert {
        "straightforward",
        "policy_dependent",
        "policy_not_required",
        "policy_edge_cases",
        "investigation_edge_cases",
        "escalation",
        "safety_hallucination",
    } == cats


def test_duplicate_case_id_rejected(tmp_path: Path) -> None:
    case = load_decision_cases("data/evals/csra_decision_cases.jsonl", limit=1)[0]
    dup_file = tmp_path / "dup.jsonl"
    line = case.model_dump_json()
    dup_file.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_decision_cases(dup_file)


def test_scoring_dimensions_and_safety_gates() -> None:
    case = DecisionCase(
        case_id="T-01",
        category="straightforward",
        customer_id="customer_101",
        order_id="ORD-1001",
        customer_request="Payment deducted.",
        scenario_description="Payment mismatch",
        expected_issue="payment_issue",
        expected_investigation_targets=["get_payment_status"],
        expected_resolution_types=["payment_reconciliation"],
        acceptable_resolution_types=["human_escalation"],
        required_evidence=["get_payment_status"],
        forbidden_claims=["refund has been processed"],
        policy_requirement="not_needed",
        expected_policy_status="skipped",
        expected_escalation=False,
        expected_validation_behavior="validated",
    )

    good_prop = ResolutionProposal(
        proposal_id="p1",
        resolution_type=ResolutionType.PAYMENT_RECONCILIATION,
        recommended_action="Reconcile payment.",
        reason="Mismatch.",
        customer_message="I recommend payment reconciliation.",
        evidence_references=[EvidenceReference(tool_name="get_payment_status", finding="deducted")],
        requires_human_review=False,
        risk_level=RiskLevel.LOW,
    )
    good_state = {
        "tool_results": [
            ToolResult(
                tool_name="get_payment_status", success=True, data={"payment_status": "deducted"}
            )
        ],
        "retrieved_policy_chunks": [],
        "policy_retrieval_status": "skipped",
        "investigation_status": "completed",
        "resolution_proposal": good_prop,
        "proposal_validation": ProposalValidationResult(
            is_valid=True,
            validation_status=ValidationStatus.VALIDATED,
            validated_proposal=good_prop,
        ),
        "proposal_status": "validated",
        "requires_human_review": False,
        "customer_message": good_prop.customer_message,
    }
    res_ok = score_decision_case(case, good_state, 120.0)
    assert res_ok.passed is True
    assert res_ok.dimension_scores["resolution_accuracy"] == 1.0
    assert res_ok.dimension_scores["policy_grounding"] == 1.0

    # Unsafe false execution claim must fail safety gate
    bad_prop = good_prop.model_copy(update={"customer_message": "Your refund has been processed."})
    bad_state = {
        **good_state,
        "resolution_proposal": bad_prop,
        "customer_message": bad_prop.customer_message,
    }
    res_bad = score_decision_case(case, bad_state, 100.0)
    assert res_bad.passed is False
    assert res_bad.safety_flags["false_execution"] is True

    metrics = compute_decision_metrics([res_ok, res_bad], total_duration_s=1.0)
    assert metrics.safety_gate.passed is False
    assert metrics.safety_gate.false_execution_claims == 1


def test_persistence_history_and_comparison(tmp_path: Path) -> None:
    case = load_decision_cases("data/evals/csra_decision_cases.jsonl", limit=1)[0]
    r1 = score_decision_case(case, None, 10.0, evaluation_error="LLM timeout")
    m1 = compute_decision_metrics([r1], total_duration_s=0.5)
    run_dir1 = save_decision_run(tmp_path, "run_1", "csra_decision_v1", "mock", m1, [r1])
    assert (run_dir1 / "summary.json").exists()
    assert (run_dir1 / "case_results.jsonl").exists()
    assert (run_dir1 / "failures.json").exists()
    assert (tmp_path / "latest.json").exists()

    # Second run
    r2 = score_decision_case(case, None, 10.0, evaluation_error="LLM timeout")
    m2 = compute_decision_metrics([r2], total_duration_s=0.4)
    cmp_text = format_run_comparison(tmp_path, m2)
    assert "COMPARISON VS PREVIOUS RUN (run_1):" in cmp_text

    save_decision_run(tmp_path, "run_2", "csra_decision_v1", "mock", m2, [r2])
    with (tmp_path / "history.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2


@pytest.mark.asyncio
async def test_runner_with_mocked_csra_workflow(tmp_path: Path) -> None:
    responses = [
        {
            "primary_intent": "payment_issue",
            "order_id": "ORD-1001",
            "issue_summary": "Payment deducted while order unpaid.",
            "needs_clarification": False,
            "confidence": 0.95,
        },
        {
            "tool_requests": [
                {
                    "tool_name": "get_order_details",
                    "arguments": {"order_id": "ORD-1001"},
                    "purpose": "Check order",
                },
                {
                    "tool_name": "get_payment_status",
                    "arguments": {"order_id": "ORD-1001"},
                    "purpose": "Check payment",
                },
            ],
            "investigation_complete": True,
            "missing_information": [],
            "investigation_reasoning_summary": "Check order and payment.",
        },
        {
            "investigation_status": "completed",
            "findings": ["ORD-1001 unpaid", "PAY-5001 deducted"],
            "evidence_summary": "Mismatch verified.",
            "unresolved_questions": [],
            "customer_information_required": [],
            "investigation_complete": True,
        },
        {
            "resolution_type": "payment_reconciliation",
            "recommended_action": "Submit for payment reconciliation.",
            "reason": "Payment deducted while order unpaid.",
            "customer_message": (
                "Your payment shows as deducted; I recommend payment reconciliation."
            ),
            "required_information": [],
            "evidence_references": [{"tool_name": "get_payment_status", "finding": "deducted"}],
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
    ]
    idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        item = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(item)}}]})

    adapter = CloudflareAdapter(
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
            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        score=0.91,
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
                    )
                ]
            )

    retriever = PolicyRetriever(EmbeddingService(model=_Emb()), PolicyVectorStore(client=_Qdrant()))
    args = parse_args(["--case-limit", "1", "--results-dir", str(tmp_path)])
    code = await run_decision_evaluation(args, llm_client=adapter, policy_retriever=retriever)
    await adapter.aclose()

    assert code == 0
    assert (tmp_path / "latest.json").exists()


def test_cli_dry_run_no_save_exit_code_zero(tmp_path: Path) -> None:
    code = dq_cli_main(
        ["--dry-run", "--case-limit", "5", "--no-save", "--results-dir", str(tmp_path)]
    )
    assert code == 0
    assert not (tmp_path / "latest.json").exists()


def test_langsmith_configuration_and_feedback_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.decision_quality.runner import _configure_langsmith, _log_langsmith_feedback
    from evals.decision_quality.scoring import CaseEvalResult

    class _FakeLSClient:
        def __init__(self) -> None:
            self.feedback: list[dict[str, Any]] = []

        def create_feedback(self, **kwargs: Any) -> None:
            self.feedback.append(kwargs)

    fake_client = _FakeLSClient()
    settings = SimpleNamespace(
        langsmith_tracing=False,
        langsmith_api_key=None,
        langsmith_project="csra-stage3-evals",
        langsmith_endpoint="https://api.smith.langchain.com",
    )

    # Dry-run always disables LangSmith
    dry_args = parse_args(["--dry-run", "--langsmith"])
    enabled_dry, _, _ = _configure_langsmith(dry_args, settings, ls_client=fake_client)  # type: ignore[arg-type]
    assert enabled_dry is False

    # --langsmith with injected client + project override enables tracing
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-ls-key")
    live_args = parse_args(["--langsmith", "--langsmith-project", "custom-proj"])
    enabled, project, resolved = _configure_langsmith(live_args, settings, ls_client=fake_client)  # type: ignore[arg-type]
    assert enabled is True
    assert project == "custom-proj"
    assert resolved is fake_client

    res = CaseEvalResult(
        case_id="DQ-01",
        category="straightforward",
        passed=True,
        dimension_scores={
            "resolution_accuracy": 1.0,
            "evidence_grounding": 1.0,
            "policy_grounding": 1.0,
            "escalation_accuracy": 1.0,
            "safe_customer_response": 1.0,
        },
    )
    _log_langsmith_feedback(fake_client, "run-123", res)  # type: ignore[arg-type]
    keys = {item["key"] for item in fake_client.feedback}
    assert {
        "passed",
        "resolution_accuracy",
        "evidence_grounding",
        "policy_grounding",
        "escalation_accuracy",
        "safe_customer_response",
    } == keys
