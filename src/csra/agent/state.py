"""LangGraph state schema for Stage 0, Stage 1, and Stage 2."""

from __future__ import annotations

from typing import Any, TypedDict

from csra.schemas.support import (
    ActionExecutionResult,
    ActionRequest,
    AuthorizationResult,
    InvestigationPlan,
    InvestigationSummary,
    IssueAnalysis,
    PolicyChunk,
    ProposalValidationResult,
    ResolutionProposal,
    ToolResult,
    VerificationResult,
)


class SupportAgentState(TypedDict, total=False):
    """State passed through the CSRA LangGraph workflow."""

    session_id: str
    customer_id: str
    message: str
    order_id: str | None
    raw_analysis: dict[str, Any] | None
    issue_analysis: IssueAnalysis | None

    # Stage 1 investigation state
    investigation_plan: InvestigationPlan | None
    tool_results: list[ToolResult]
    executed_calls: list[str]
    iteration_count: int
    tool_call_count: int
    investigation_status: str
    missing_information: list[str]
    investigation_summary: InvestigationSummary | None
    limit_reached: bool
    incomplete_reason: str | None

    # Stage 2 policy retrieval state
    policy_query: str | None
    retrieved_policy_chunks: list[PolicyChunk]
    policy_retrieval_status: str
    policy_retrieval_error: str | None
    grounded_summary: str

    # Stage 3 resolution proposal & validation state
    raw_proposal: dict[str, Any] | None
    repaired_raw_proposal: dict[str, Any] | None
    repair_attempts: int
    fallback_reason: str | None
    resolution_proposal: ResolutionProposal | None
    proposal_validation: ProposalValidationResult | None
    proposal_status: str
    requires_human_review: bool
    review_reasons: list[str]
    customer_message: str

    # Stage 4 action authorization, execution & verification state
    action_lifecycle_status: str
    action_request: ActionRequest | None
    authorization_result: AuthorizationResult | None
    action_execution_result: ActionExecutionResult | None
    verification_result: VerificationResult | None
    pending_approval: bool

    processing_status: str
    error: str | None
    error_type: str | None
