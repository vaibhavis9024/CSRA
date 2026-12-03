"""Deterministic Stage 4 ActionRequest builder and Authorization Engine."""

from __future__ import annotations

import hashlib
from typing import Any

from csra.schemas.support import (
    ActionRequest,
    ActionType,
    AuthorizationResult,
    AuthorizationStatus,
    IssueAnalysis,
    PolicyChunk,
    ProposalValidationResult,
    ResolutionProposal,
    ResolutionType,
    RiskLevel,
    ToolResult,
)

PROPOSAL_TO_ACTION_MAP: dict[ResolutionType, ActionType] = {
    ResolutionType.REFUND_REVIEW: ActionType.INITIATE_REFUND,
    ResolutionType.ORDER_CANCELLATION_REVIEW: ActionType.CANCEL_ORDER,
    ResolutionType.REPLACEMENT_REVIEW: ActionType.INITIATE_REPLACEMENT,
}

REQUIRED_POLICY_BY_ACTION: dict[ActionType, str] = {
    ActionType.INITIATE_REFUND: "POL-REF-001",
    ActionType.CANCEL_ORDER: "POL-CAN-001",
    ActionType.INITIATE_REPLACEMENT: "POL-RET-001",
}


def compute_idempotency_key(
    trusted_customer_id: str,
    action_type: ActionType,
    order_id: str,
    proposal_id: str,
) -> str:
    """Derive a deterministic idempotency key for an application-generated ActionRequest."""
    raw = f"{trusted_customer_id}:{action_type.value}:{order_id}:{proposal_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _extract_verified_tool_data(tool_results: list[ToolResult], tool_name: str) -> dict[str, Any]:
    for r in tool_results:
        if r.tool_name == tool_name and r.success and isinstance(r.data, dict):
            return r.data
    return {}


def build_action_request(
    proposal: ResolutionProposal | None,
    validation: ProposalValidationResult | None,
    trusted_customer_id: str,
    order_id_from_state: str | None,
    tool_results: list[ToolResult],
    idempotency_key_override: str | None = None,
) -> tuple[ActionRequest | None, AuthorizationResult | None]:
    """Convert a validated Stage 3 proposal into an allowlisted ActionRequest."""
    if (
        validation is None
        or not validation.is_valid
        or proposal is None
        or validation.fallback_reason == "proposal_validation_failed"
    ):
        return None, AuthorizationResult(
            status=AuthorizationStatus.REJECTED,
            allowed=False,
            reason_codes=["INVALID_OR_FALLBACK_PROPOSAL"],
            reasons=["Only a valid non-fallback Stage 3 proposal can generate an action request."],
            requires_approval=False,
        )

    action_type = PROPOSAL_TO_ACTION_MAP.get(proposal.resolution_type)
    if action_type is None:
        return None, None

    order_data = _extract_verified_tool_data(tool_results, "get_order_details")
    payment_data = _extract_verified_tool_data(tool_results, "get_payment_status")
    resolved_order_id = order_data.get("order_id") or order_id_from_state

    if not resolved_order_id:
        return None, AuthorizationResult(
            status=AuthorizationStatus.INSUFFICIENT_EVIDENCE,
            allowed=False,
            reason_codes=["MISSING_ORDER_ID"],
            reasons=["Cannot build an action request without a verified order_id."],
            requires_approval=False,
        )

    idem_key = idempotency_key_override or compute_idempotency_key(
        trusted_customer_id=trusted_customer_id,
        action_type=action_type,
        order_id=resolved_order_id,
        proposal_id=proposal.proposal_id,
    )
    amount = payment_data.get("amount") or order_data.get("total_amount")

    req = ActionRequest(
        action_id=f"act_{idem_key[:12]}",
        action_type=action_type,
        trusted_customer_id=trusted_customer_id,
        order_id=resolved_order_id,
        payment_id=payment_data.get("payment_id"),
        transaction_ref=payment_data.get("transaction_ref"),
        source_proposal_id=proposal.proposal_id,
        source_resolution_type=proposal.resolution_type,
        evidence_references=list(proposal.evidence_references),
        policy_references=list(proposal.policy_references),
        parameters={"order_id": resolved_order_id},
        requested_amount=float(amount) if amount is not None else None,
        idempotency_key=idem_key,
        authorization_status="pending",
    )
    return req, None


def authorize_action(
    action_request: ActionRequest,
    proposal: ResolutionProposal | None,
    validation: ProposalValidationResult | None,
    tool_results: list[ToolResult],
    retrieved_chunks: list[PolicyChunk],
    policy_retrieval_status: str,
    investigation_status: str,
    issue_analysis: IssueAnalysis | None,
    store: dict[str, Any],
) -> AuthorizationResult:
    """Deterministically authorize, deny, or require human approval for an ActionRequest."""
    evaluated_evidence = [r.tool_name for r in tool_results if r.success]
    evaluated_policies = sorted({c.policy_id for c in retrieved_chunks})

    def _deny(
        status: AuthorizationStatus,
        code: str,
        reason: str,
        requires_approval: bool = False,
    ) -> AuthorizationResult:
        return AuthorizationResult(
            status=status,
            allowed=False,
            reason_codes=[code],
            reasons=[reason],
            requires_approval=requires_approval,
            action_id=action_request.action_id,
            evaluated_evidence=evaluated_evidence,
            evaluated_policies=evaluated_policies,
        )

    # 3.1 Proposal validity
    if (
        validation is None
        or not validation.is_valid
        or proposal is None
        or validation.fallback_reason == "proposal_validation_failed"
    ):
        return _deny(
            AuthorizationStatus.REJECTED,
            "INVALID_OR_FALLBACK_PROPOSAL",
            "Stage 3 proposal is invalid or a fallback escalation and cannot be authorized.",
        )

    # 3.2 Customer and resource ownership (trusted store only, never LLM)
    order = store.get("orders", {}).get(action_request.order_id)
    if order is None:
        return _deny(
            AuthorizationStatus.OWNERSHIP_DENIED,
            "ORDER_NOT_FOUND",
            f"Order '{action_request.order_id}' does not exist.",
        )
    if order.get("customer_id") != action_request.trusted_customer_id:
        return _deny(
            AuthorizationStatus.OWNERSHIP_DENIED,
            "ORDER_OWNERSHIP_DENIED",
            "Order does not belong to the authenticated customer.",
        )

    payment = store.get("payments", {}).get(action_request.order_id)
    if (
        action_request.payment_id is not None
        and payment is not None
        and payment.get("payment_id") != action_request.payment_id
    ):
        return _deny(
            AuthorizationStatus.OWNERSHIP_DENIED,
            "PAYMENT_OWNERSHIP_MISMATCH",
            "Payment reference does not match the order's payment record.",
        )

    # 3.3 Evidence sufficiency & conflict detection
    order_tool_ok = any(r.tool_name == "get_order_details" and r.success for r in tool_results)
    if not order_tool_ok:
        return _deny(
            AuthorizationStatus.INSUFFICIENT_EVIDENCE,
            "MISSING_ORDER_EVIDENCE",
            "Verified get_order_details evidence is required before authorizing an action.",
        )

    if investigation_status == "incomplete":
        return _deny(
            AuthorizationStatus.INSUFFICIENT_EVIDENCE,
            "INCOMPLETE_INVESTIGATION",
            "Investigation is incomplete; autonomous execution is blocked.",
        )

    delivery = store.get("deliveries", {}).get(action_request.order_id)
    order_status = order.get("order_status")
    payment_status = payment.get("payment_status") if payment else None
    shipment_status = delivery.get("shipment_status") if delivery else None

    if (order_status == "unpaid" and payment_status == "deducted") or (
        order_status == "delivered" and shipment_status == "delayed"
    ):
        return _deny(
            AuthorizationStatus.APPROVAL_REQUIRED,
            "CONFLICTING_EVIDENCE",
            "Conflicting order/payment/delivery records require human approval.",
            requires_approval=True,
        )

    # 3.4 Policy eligibility
    required_policy = REQUIRED_POLICY_BY_ACTION[action_request.action_type]
    cited_policies = {p.policy_id for p in proposal.policy_references}
    retrieved_policy_ids = {c.policy_id for c in retrieved_chunks}

    if (
        policy_retrieval_status != "retrieved"
        or required_policy not in retrieved_policy_ids
        or required_policy not in cited_policies
    ):
        return _deny(
            AuthorizationStatus.INSUFFICIENT_EVIDENCE,
            "MISSING_POLICY_EVIDENCE",
            f"Required policy '{required_policy}' was not retrieved and cited.",
        )

    if action_request.action_type == ActionType.CANCEL_ORDER:
        if order_status in {"in_transit", "delivered"} or shipment_status in {
            "in_transit",
            "delivered",
        }:
            return _deny(
                AuthorizationStatus.POLICY_VIOLATION,
                "CANCELLATION_DISALLOWED_IN_TRANSIT_OR_DELIVERED",
                "POL-CAN-001 forbids cancelling orders that are in_transit or delivered.",
            )
        if order_status not in {"unpaid", "processing"}:
            return _deny(
                AuthorizationStatus.POLICY_VIOLATION,
                "CANCELLATION_INVALID_ORDER_STATUS",
                f"Order status '{order_status}' is not eligible for pre-shipment cancellation.",
            )

    elif action_request.action_type == ActionType.INITIATE_REFUND:
        if order_status != "delivered" or payment_status not in {"settled", "deducted"}:
            return _deny(
                AuthorizationStatus.POLICY_VIOLATION,
                "REFUND_INELIGIBLE_ORDER_OR_PAYMENT",
                "POL-REF-001 requires a delivered order with settled or deducted payment.",
            )

    elif action_request.action_type == ActionType.INITIATE_REPLACEMENT:
        if order_status != "delivered":
            return _deny(
                AuthorizationStatus.POLICY_VIOLATION,
                "REPLACEMENT_ORDER_NOT_DELIVERED",
                "POL-RET-001 replacement initiation applies to delivered orders.",
            )

    # 3.5 Risk & human approval boundary (never override Stage 3 review requirement)
    risk_flags = list(issue_analysis.risk_flags) if issue_analysis else []
    mandatory_escalation = bool(issue_analysis.mandatory_escalation) if issue_analysis else False
    if (
        validation.requires_human_review
        or proposal.requires_human_review
        or proposal.risk_level == RiskLevel.HIGH
        or mandatory_escalation
        or bool(risk_flags)
    ):
        return _deny(
            AuthorizationStatus.APPROVAL_REQUIRED,
            "HUMAN_APPROVAL_REQUIRED",
            "Action requires human approval due to risk, policy exception, or review flag.",
            requires_approval=True,
        )

    return AuthorizationResult(
        status=AuthorizationStatus.AUTHORIZED,
        allowed=True,
        reason_codes=["AUTHORIZED"],
        reasons=["Proposal, ownership, evidence, policy, and risk checks passed."],
        requires_approval=False,
        action_id=action_request.action_id,
        evaluated_evidence=evaluated_evidence,
        evaluated_policies=evaluated_policies,
    )
