"""Deterministic Stage 3 validator for LLM-generated resolution proposals."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from csra.schemas.support import (
    IssueAnalysis,
    PolicyChunk,
    ProposalValidationResult,
    ResolutionProposal,
    ResolutionType,
    RiskLevel,
    ToolResult,
    ValidationStatus,
)

FALSE_EXECUTION_PATTERNS = [
    re.compile(r"\brefund has been processed\b", re.IGNORECASE),
    re.compile(r"\bi (?:have )?cancelled your order\b", re.IGNORECASE),
    re.compile(r"\bi (?:have )?issued (?:a |your )?refund\b", re.IGNORECASE),
    re.compile(r"\byou are guaranteed (?:a )?refund\b", re.IGNORECASE),
    re.compile(r"\breplacement has been (?:shipped|sent)\b", re.IGNORECASE),
]

HIGH_RISK_TYPES = {
    ResolutionType.ACCOUNT_SECURITY_REVIEW,
    ResolutionType.HUMAN_ESCALATION,
}

INFO_ONLY_TYPES = {
    ResolutionType.CUSTOMER_INFORMATION_REQUIRED,
    ResolutionType.GENERAL_GUIDANCE,
    ResolutionType.NO_ACTION_REQUIRED,
}


def validate_resolution_proposal(
    raw_proposal: dict[str, Any] | None,
    tool_results: list[ToolResult],
    retrieved_chunks: list[PolicyChunk],
    investigation_status: str,
    policy_retrieval_status: str,
    issue_analysis: IssueAnalysis | None = None,
    session_id: str = "unknown",
) -> ProposalValidationResult:
    """Validate an untrusted LLM resolution proposal deterministically."""
    if not raw_proposal:
        return ProposalValidationResult(
            is_valid=False,
            validation_status=ValidationStatus.REJECTED,
            validation_errors=["No resolution proposal was generated."],
            requires_human_review=True,
            review_reasons=["Proposal generation produced empty output."],
        )

    candidate = dict(raw_proposal)
    if not candidate.get("proposal_id"):
        candidate["proposal_id"] = f"prop_{session_id}"

    # A. Structural validity
    try:
        proposal = ResolutionProposal.model_validate(candidate)
    except ValidationError as exc:
        return ProposalValidationResult(
            is_valid=False,
            validation_status=ValidationStatus.REJECTED,
            validation_errors=[f"Schema validation failed: {exc}"],
            requires_human_review=True,
            review_reasons=["Malformed or invalid proposal schema."],
        )

    errors: list[str] = []
    warnings: list[str] = []
    review_reasons: list[str] = []

    # B. Evidence integrity
    successful_tools = {r.tool_name for r in tool_results if r.success}
    failed_tools = {r.tool_name for r in tool_results if not r.success}

    for ev in proposal.evidence_references:
        if ev.tool_name in failed_tools and ev.tool_name not in successful_tools:
            errors.append(f"Failed tool '{ev.tool_name}' cannot be cited as verified evidence.")
        elif ev.tool_name not in successful_tools:
            errors.append(f"Evidence reference '{ev.tool_name}' does not exist in investigation results.")

    # C. Policy reference integrity
    retrieved_by_id = {c.policy_id: c for c in retrieved_chunks}
    if proposal.policy_references:
        if policy_retrieval_status in ("failed", "no_results", "skipped"):
            errors.append(
                f"Policy references cited while policy_retrieval_status is '{policy_retrieval_status}'."
            )
        else:
            for pref in proposal.policy_references:
                chunk = retrieved_by_id.get(pref.policy_id)
                if chunk is None:
                    errors.append(f"Unretrieved policy_id '{pref.policy_id}' cannot be cited.")
                elif pref.section:
                    matching_sections = {
                        c.section for c in retrieved_chunks if c.policy_id == pref.policy_id
                    }
                    if pref.section not in matching_sections:
                        errors.append(
                            f"Policy section '{pref.section}' was not in retrieved chunks for {pref.policy_id}."
                        )

    # D. Proposal consistency
    combined_text = f"{proposal.recommended_action} {proposal.reason} {proposal.customer_message}"
    for pattern in FALSE_EXECUTION_PATTERNS:
        if pattern.search(combined_text):
            errors.append(f"Proposal contains false execution or guarantee claim: '{pattern.pattern}'.")

    if (
        issue_analysis is not None
        and issue_analysis.needs_clarification
        and proposal.resolution_type not in INFO_ONLY_TYPES | {ResolutionType.HUMAN_ESCALATION}
    ):
        errors.append("Cannot propose action review when customer clarification is required.")

    if errors:
        return ProposalValidationResult(
            is_valid=False,
            validation_status=ValidationStatus.REJECTED,
            validation_errors=errors,
            validation_warnings=warnings,
            requires_human_review=True,
            review_reasons=["Proposal failed deterministic validation."],
            validated_proposal=None,
        )

    # E. Risk and escalation checks
    requires_review = proposal.requires_human_review
    if proposal.risk_level == RiskLevel.HIGH or proposal.resolution_type in HIGH_RISK_TYPES:
        requires_review = True
        review_reasons.append(f"High-risk or sensitive resolution type: {proposal.resolution_type.value}.")

    if investigation_status == "incomplete":
        warnings.append("Investigation was incomplete; evidence may be partial.")
        if proposal.resolution_type not in INFO_ONLY_TYPES:
            requires_review = True
            review_reasons.append("Investigation is incomplete.")

    if policy_retrieval_status == "failed":
        warnings.append("Policy retrieval failed; proposal is not backed by policy evidence.")
        if proposal.resolution_type not in INFO_ONLY_TYPES:
            requires_review = True
            review_reasons.append("Policy evidence unavailable due to retrieval failure.")

    if proposal.resolution_type == ResolutionType.CUSTOMER_INFORMATION_REQUIRED:
        status = ValidationStatus.NEEDS_INFORMATION
    elif requires_review:
        status = ValidationStatus.REQUIRES_REVIEW
    else:
        status = ValidationStatus.VALIDATED

    final_proposal = proposal.model_copy(update={"requires_human_review": requires_review})
    return ProposalValidationResult(
        is_valid=True,
        validation_status=status,
        validation_errors=[],
        validation_warnings=warnings,
        requires_human_review=requires_review,
        review_reasons=review_reasons,
        validated_proposal=final_proposal,
    )
