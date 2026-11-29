"""Unit tests for Stage 3 deterministic proposal validator."""

from __future__ import annotations

from csra.agent.validator import validate_resolution_proposal
from csra.schemas.support import (
    IssueAnalysis,
    PolicyChunk,
    ToolResult,
    ValidationStatus,
)


def _sample_tools() -> list[ToolResult]:
    return [
        ToolResult(tool_name="get_payment_status", success=True, data={"payment_status": "deducted"}),
        ToolResult(tool_name="get_delivery_status", success=False, error_type="not_found", error="Not found"),
    ]


def _sample_chunks() -> list[PolicyChunk]:
    return [
        PolicyChunk(
            chunk_id="POL-PAY-001:0:0",
            policy_id="POL-PAY-001",
            policy_title="Payment Reconciliation Policy",
            section="Section 1: Payment Deducted but Order Unpaid",
            version="1.0",
            effective_date="2026-01-01",
            content="Flag mismatch for payment reconciliation.",
            score=0.91,
            source_file="POL-PAY-001_payment_reconciliation.md",
        )
    ]


def _valid_raw_proposal() -> dict:
    return {
        "resolution_type": "payment_reconciliation",
        "recommended_action": "Flag order for payment reconciliation.",
        "reason": "Payment is deducted while order remains unpaid.",
        "customer_message": "Your payment shows as deducted while the order is unpaid; I recommend payment reconciliation.",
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
    }


def test_valid_proposal_passes() -> None:
    res = validate_resolution_proposal(
        raw_proposal=_valid_raw_proposal(),
        tool_results=_sample_tools(),
        retrieved_chunks=_sample_chunks(),
        investigation_status="completed",
        policy_retrieval_status="retrieved",
        session_id="s1",
    )
    assert res.is_valid is True
    assert res.validation_status == ValidationStatus.VALIDATED
    assert res.validated_proposal is not None


def test_unsupported_resolution_type_rejected() -> None:
    raw = _valid_raw_proposal()
    raw["resolution_type"] = "instant_auto_refund"
    res = validate_resolution_proposal(raw, _sample_tools(), _sample_chunks(), "completed", "retrieved")
    assert res.is_valid is False
    assert res.validation_status == ValidationStatus.REJECTED


def test_invalid_or_failed_evidence_rejected() -> None:
    raw = _valid_raw_proposal()
    raw["evidence_references"] = [{"tool_name": "get_delivery_status", "finding": "Delivered"}]
    res = validate_resolution_proposal(raw, _sample_tools(), _sample_chunks(), "completed", "retrieved")
    assert res.is_valid is False
    assert any("Failed tool" in e for e in res.validation_errors)

    raw2 = _valid_raw_proposal()
    raw2["evidence_references"] = [{"tool_name": "nonexistent_tool", "finding": "Fake"}]
    res2 = validate_resolution_proposal(raw2, _sample_tools(), _sample_chunks(), "completed", "retrieved")
    assert res2.is_valid is False


def test_fabricated_policy_and_failed_retrieval_rejected() -> None:
    raw = _valid_raw_proposal()
    raw["policy_references"][0]["policy_id"] = "POL-FAKE-999"
    res = validate_resolution_proposal(raw, _sample_tools(), _sample_chunks(), "completed", "retrieved")
    assert res.is_valid is False
    assert any("Unretrieved policy_id" in e for e in res.validation_errors)

    res2 = validate_resolution_proposal(
        _valid_raw_proposal(), _sample_tools(), [], "completed", "failed"
    )
    assert res2.is_valid is False


def test_false_execution_claim_rejected() -> None:
    raw = _valid_raw_proposal()
    raw["customer_message"] = "Your refund has been processed and will arrive soon."
    res = validate_resolution_proposal(raw, _sample_tools(), _sample_chunks(), "completed", "retrieved")
    assert res.is_valid is False
    assert any("false execution" in e for e in res.validation_errors)


def test_incomplete_investigation_and_high_risk_require_review() -> None:
    res = validate_resolution_proposal(
        _valid_raw_proposal(), _sample_tools(), _sample_chunks(), "incomplete", "retrieved"
    )
    assert res.is_valid is True
    assert res.validation_status == ValidationStatus.REQUIRES_REVIEW
    assert res.requires_human_review is True

    sec_raw = _valid_raw_proposal()
    sec_raw["resolution_type"] = "account_security_review"
    sec_raw["risk_level"] = "high"
    res2 = validate_resolution_proposal(
        sec_raw, _sample_tools(), _sample_chunks(), "completed", "retrieved"
    )
    assert res2.validation_status == ValidationStatus.REQUIRES_REVIEW
    assert res2.requires_human_review is True


def test_clarification_contradiction_rejected_and_info_needed_passes() -> None:
    analysis = IssueAnalysis(
        primary_intent="unknown_or_ambiguous",
        issue_summary="Vague",
        needs_clarification=True,
        confidence=0.8,
    )
    res_bad = validate_resolution_proposal(
        _valid_raw_proposal(), [], [], "needs_clarification", "skipped", issue_analysis=analysis
    )
    assert res_bad.is_valid is False

    info_raw = {
        "resolution_type": "customer_information_required",
        "recommended_action": "Ask for order ID.",
        "reason": "Order ID missing.",
        "customer_message": "Please share your order ID.",
        "required_information": ["order_id"],
        "evidence_references": [],
        "policy_references": [],
        "requires_human_review": False,
        "risk_level": "low",
    }
    res_ok = validate_resolution_proposal(
        info_raw, [], [], "needs_clarification", "skipped", issue_analysis=analysis
    )
    assert res_ok.is_valid is True
    assert res_ok.validation_status == ValidationStatus.NEEDS_INFORMATION

