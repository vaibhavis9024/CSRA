"""Pydantic schemas for Stage 0 understanding, Stage 1 investigation, and Stage 2 policy RAG."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class SupportRequest(BaseModel):
    """Incoming customer support API request."""

    session_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1, max_length=5000)
    order_id: str | None = None


class IssueAnalysis(BaseModel):
    """Structured LLM output for Stage 0 request understanding."""

    primary_intent: str = Field(..., min_length=1)
    secondary_intents: list[str] = Field(default_factory=list)
    order_id: str | None = None
    issue_summary: str = Field(..., min_length=1)
    extracted_entities: dict[str, str] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)
    mandatory_escalation: bool = False


class ToolRequest(BaseModel):
    """A single read-only tool call requested by the investigation planner."""

    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    purpose: str = Field(..., min_length=1)


class InvestigationPlan(BaseModel):
    """Structured LLM output for planning the next investigation step."""

    tool_requests: list[ToolRequest] = Field(default_factory=list)
    investigation_complete: bool = False
    missing_information: list[str] = Field(default_factory=list)
    investigation_reasoning_summary: str = Field(..., min_length=1)


class ToolResult(BaseModel):
    """Structured result returned by the controlled tool registry."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    error_type: Literal[
        "not_found",
        "access_denied",
        "invalid_arguments",
        "unknown_tool",
        "execution_error",
        "dependency_blocked",
    ] | None = None
    data: dict[str, Any] | None = None
    error: str | None = None


class PolicyChunk(BaseModel):
    """A single policy chunk retrieved from Qdrant with full source metadata."""

    chunk_id: str
    policy_id: str
    policy_title: str
    section: str
    version: str
    effective_date: str
    policy_category: str = ""
    content: str
    score: float = 0.0
    source_file: str


class PolicyReference(BaseModel):
    """Concise policy citation included in SupportResponse."""

    policy_id: str
    policy_title: str
    section: str
    version: str
    score: float
    source_file: str


class PolicyRetrievalResult(BaseModel):
    """Result of a policy retrieval query."""

    query: str
    status: Literal["retrieved", "no_results", "failed", "skipped"]
    chunks: list[PolicyChunk] = Field(default_factory=list)
    error: str | None = None


class InvestigationSummary(BaseModel):
    """Evidence-grounded investigation summary produced at the end of Stage 1/2."""

    investigation_status: Literal["completed", "incomplete", "needs_clarification", "failed"]
    findings: list[str] = Field(default_factory=list)
    evidence_summary: str = Field(..., min_length=1)
    unresolved_questions: list[str] = Field(default_factory=list)
    customer_information_required: list[str] = Field(default_factory=list)
    investigation_complete: bool = False


class ResolutionType(StrEnum):
    """Finite set of supported CSRA resolution proposal categories."""

    PAYMENT_RECONCILIATION = "payment_reconciliation"
    REFUND_REVIEW = "refund_review"
    ORDER_CANCELLATION_REVIEW = "order_cancellation_review"
    DELIVERY_INVESTIGATION = "delivery_investigation"
    RETURN_REVIEW = "return_review"
    REPLACEMENT_REVIEW = "replacement_review"
    ACCOUNT_SECURITY_REVIEW = "account_security_review"
    CUSTOMER_INFORMATION_REQUIRED = "customer_information_required"
    GENERAL_GUIDANCE = "general_guidance"
    HUMAN_ESCALATION = "human_escalation"
    NO_ACTION_REQUIRED = "no_action_required"


class RiskLevel(StrEnum):
    """Risk classification for a proposed resolution."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ValidationStatus(StrEnum):
    """Deterministic validation outcome for a resolution proposal."""

    VALIDATED = "validated"
    REJECTED = "rejected"
    REQUIRES_REVIEW = "requires_review"
    NEEDS_INFORMATION = "needs_information"


class EvidenceReference(BaseModel):
    """Reference linking a proposal claim to an actual Stage 1 tool result."""

    tool_name: str = Field(..., min_length=1)
    finding: str = Field(..., min_length=1)


class MissingField(BaseModel):
    """Structured missing-information entry requested from the customer."""

    field: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class ResolutionProposal(BaseModel):
    """Structured Stage 3 resolution proposal (recommendation only, never executed)."""

    proposal_id: str = Field(..., min_length=1)
    resolution_type: ResolutionType
    recommended_action: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    customer_message: str = Field(..., min_length=1)
    required_information: list[str] = Field(default_factory=list)
    missing_fields: list[MissingField] = Field(default_factory=list)
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
    policy_references: list[PolicyReference] = Field(default_factory=list)
    requires_human_review: bool = False
    risk_level: RiskLevel = RiskLevel.LOW


class ProposalValidationResult(BaseModel):
    """Result of deterministic validation on an LLM-generated ResolutionProposal."""

    is_valid: bool
    validation_status: ValidationStatus
    validation_errors: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    repair_attempts: int = 0
    fallback_reason: str | None = None
    validated_proposal: ResolutionProposal | None = None


class ActionLifecycleStatus(StrEnum):
    """Explicit Stage 4 action lifecycle states."""

    NOT_APPLICABLE = "not_applicable"
    ACTION_REQUESTED = "action_requested"
    AUTHORIZED = "authorized"
    APPROVAL_REQUIRED = "approval_required"
    REJECTED = "rejected"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    POLICY_VIOLATION = "policy_violation"
    OWNERSHIP_DENIED = "ownership_denied"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    VERIFICATION_FAILED = "verification_failed"


class ActionType(StrEnum):
    """Strictly allowlisted simulated customer-impacting actions."""

    INITIATE_REFUND = "initiate_refund"
    CANCEL_ORDER = "cancel_order"
    INITIATE_REPLACEMENT = "initiate_replacement"


class AuthorizationStatus(StrEnum):
    """Deterministic Stage 4 authorization outcomes."""

    AUTHORIZED = "authorized"
    APPROVAL_REQUIRED = "approval_required"
    REJECTED = "rejected"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    POLICY_VIOLATION = "policy_violation"
    OWNERSHIP_DENIED = "ownership_denied"


class ActionRequest(BaseModel):
    """Application-generated, allowlisted action request derived from a validated proposal."""

    action_id: str = Field(..., min_length=1)
    action_type: ActionType
    trusted_customer_id: str = Field(..., min_length=1)
    order_id: str = Field(..., min_length=1)
    payment_id: str | None = None
    transaction_ref: str | None = None
    source_proposal_id: str = Field(..., min_length=1)
    source_resolution_type: ResolutionType
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
    policy_references: list[PolicyReference] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    requested_amount: float | None = None
    idempotency_key: str = Field(..., min_length=1)
    authorization_status: str = "pending"


class AuthorizationResult(BaseModel):
    """Structured outcome of the deterministic Stage 4 authorization engine."""

    status: AuthorizationStatus
    allowed: bool
    reason_codes: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    action_id: str | None = None
    evaluated_evidence: list[str] = Field(default_factory=list)
    evaluated_policies: list[str] = Field(default_factory=list)


class ActionExecutionResult(BaseModel):
    """Structured outcome from a simulated write tool execution."""

    action_id: str
    action_type: ActionType
    idempotency_key: str
    success: bool
    duplicate_prevented: bool = False
    status: Literal["completed", "failed", "duplicate_returned"]
    updated_record: dict[str, Any] | None = None
    error: str | None = None
    executed_at: str


class VerificationResult(BaseModel):
    """Independent post-execution verification result against the mock store."""

    status: Literal["verified", "verification_failed", "inconclusive"]
    expected_state: dict[str, Any] = Field(default_factory=dict)
    observed_state: dict[str, Any] = Field(default_factory=dict)
    record_references: list[str] = Field(default_factory=list)
    failure_reason: str | None = None


class SupportResponse(BaseModel):
    """API response returned by POST /api/v1/support."""

    session_id: str
    issue_category: str
    secondary_intents: list[str] = Field(default_factory=list)
    order_id: str | None = None
    issue_summary: str
    extracted_entities: dict[str, str] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)
    mandatory_escalation: bool = False
    processing_status: str
    investigation_status: str = "completed"
    findings: list[str] = Field(default_factory=list)
    evidence_summary: str = ""
    unresolved_questions: list[str] = Field(default_factory=list)
    investigation_complete: bool = False
    tools_executed: list[str] = Field(default_factory=list)
    policy_retrieval_status: str = "not_run"
    retrieved_policies: list[PolicyReference] = Field(default_factory=list)
    grounded_summary: str = ""
    resolution_proposal: ResolutionProposal | None = None
    proposal_validation_status: str = "not_run"
    requires_human_review: bool = False
    customer_message: str = ""
    action_lifecycle_status: str = ActionLifecycleStatus.NOT_APPLICABLE.value
    action_request: ActionRequest | None = None
    authorization_result: AuthorizationResult | None = None
    action_execution_result: ActionExecutionResult | None = None
    verification_result: VerificationResult | None = None
    pending_approval: bool = False
