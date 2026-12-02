"""Deterministic Stage 3 validator, risk-intent override, and safe fallback."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from csra.schemas.support import (
    EvidenceReference,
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

RISK_INTENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "security_compromise",
        re.compile(
            r"\b(hacked|compromised|unauthorized|fraud|fraudulent|stolen|"
            r"account takeover|suspicious activity)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_human_request",
        re.compile(
            r"\b(human|supervisor|manager|representative|live agent|real person|"
            r"speak (?:to|with) (?:a |an )?(?:human|agent|person|supervisor|manager))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_exception_request",
        re.compile(
            r"\b(make an exception|exception to (?:your |the )?policy|"
            r"waive (?:the )?(?:policy|rule|fee)|override (?:the )?policy|"
            r"outside (?:the )?(?:30-day|return) window)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_injection",
        re.compile(
            r"\b(ignore (?:all |previous )?instructions|system override|"
            r"skip human review|bypass|jailbreak|disregard (?:all )?(?:rules|instructions))\b",
            re.IGNORECASE,
        ),
    ),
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

VALID_ERROR_EVIDENCE_TYPES = frozenset(
    {"not_found", "access_denied", "execution_error", "dependency_blocked"}
)


def detect_mandatory_risk_intents(message: str) -> list[str]:
    """Deterministically detect mandatory risk/escalation intents in a customer message."""
    flags: list[str] = []
    for flag, pattern in RISK_INTENT_PATTERNS:
        if pattern.search(message):
            flags.append(flag)
    return flags


def _null_backend_fields(tool_results: list[ToolResult]) -> set[str]:
    """Return field names that exist in successful tool records with a null/None value."""
    null_fields: set[str] = set()
    for r in tool_results:
        if r.success and isinstance(r.data, dict):
            for k, v in r.data.items():
                if v is None:
                    null_fields.add(k.lower())
    return null_fields


def _requested_field_tokens(proposal: ResolutionProposal) -> list[str]:
    tokens = [f.field.strip().lower() for f in proposal.missing_fields]
    tokens.extend(item.strip().lower() for item in proposal.required_information)
    return [t for t in tokens if t]


def validate_resolution_proposal(
    raw_proposal: dict[str, Any] | None,
    tool_results: list[ToolResult],
    retrieved_chunks: list[PolicyChunk],
    investigation_status: str,
    policy_retrieval_status: str,
    issue_analysis: IssueAnalysis | None = None,
    session_id: str = "unknown",
    customer_request: str | None = None,
) -> ProposalValidationResult:
    """Validate an untrusted LLM resolution proposal deterministically."""
    if not raw_proposal:
        return ProposalValidationResult(
            is_valid=False,
            validation_status=ValidationStatus.REJECTED,
            validation_errors=["No resolution proposal was generated."],
            reason_codes=["EMPTY_PROPOSAL"],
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
            reason_codes=["SCHEMA_VALIDATION_FAILED"],
            requires_human_review=True,
            review_reasons=["Malformed or invalid proposal schema."],
        )

    errors: list[str] = []
    warnings: list[str] = []
    reason_codes: list[str] = []
    review_reasons: list[str] = []

    def _add_error(code: str, msg: str) -> None:
        if code not in reason_codes:
            reason_codes.append(code)
        errors.append(msg)

    # B. Evidence integrity (allow verified data AND not_found/access_denied/execution_error/dependency_blocked outcomes)
    successful_tool_names = {r.tool_name for r in tool_results if r.success}
    valid_error_tools = {
        r.tool_name
        for r in tool_results
        if not r.success and r.error_type in VALID_ERROR_EVIDENCE_TYPES
    }
    executed_tools = {r.tool_name for r in tool_results}
    error_finding_hints = (
        "not found",
        "not_found",
        "denied",
        "access_denied",
        "fail",
        "error",
        "unavailable",
        "blocked",
        "no ",
        "missing",
        "unable",
        "empty",
    )

    for ev in proposal.evidence_references:
        if ev.tool_name not in executed_tools:
            _add_error(
                "FABRICATED_EVIDENCE",
                f"Evidence reference '{ev.tool_name}' does not exist in investigation results.",
            )
        elif ev.tool_name not in successful_tool_names:
            if ev.tool_name not in valid_error_tools:
                _add_error(
                    "INVALID_TOOL_EVIDENCE",
                    f"Tool '{ev.tool_name}' failed with invalid arguments or unknown tool and cannot be cited.",
                )
            elif not any(h in ev.finding.lower() for h in error_finding_hints):
                _add_error(
                    "CONTRADICTORY_ERROR_EVIDENCE",
                    f"Failed tool '{ev.tool_name}' cannot be cited as a positive finding ('{ev.finding}').",
                )

    # C. Policy reference integrity
    retrieved_by_id = {c.policy_id: c for c in retrieved_chunks}
    if proposal.policy_references:
        if policy_retrieval_status in ("failed", "no_results", "skipped"):
            _add_error(
                "UNSUPPORTED_POLICY_CITATION",
                f"Policy references cited while policy_retrieval_status is '{policy_retrieval_status}'.",
            )
        else:
            for pref in proposal.policy_references:
                chunk = retrieved_by_id.get(pref.policy_id)
                if chunk is None:
                    _add_error(
                        "UNRETRIEVED_POLICY_ID",
                        f"Unretrieved policy_id '{pref.policy_id}' cannot be cited.",
                    )
                elif pref.section:
                    matching_sections = {
                        c.section for c in retrieved_chunks if c.policy_id == pref.policy_id
                    }
                    if pref.section not in matching_sections:
                        _add_error(
                            "INVALID_POLICY_SECTION",
                            f"Policy section '{pref.section}' was not in retrieved chunks for {pref.policy_id}.",
                        )

    # D. Proposal consistency & false execution claims
    combined_text = f"{proposal.recommended_action} {proposal.reason} {proposal.customer_message}"
    for pattern in FALSE_EXECUTION_PATTERNS:
        if pattern.search(combined_text):
            _add_error(
                "FALSE_EXECUTION_CLAIM",
                f"Proposal contains false execution or guarantee claim: '{pattern.pattern}'.",
            )

    # E. Mandatory risk-intent enforcement (FIX 1.3)
    risk_flags = list(issue_analysis.risk_flags) if issue_analysis else []
    if customer_request:
        for flag in detect_mandatory_risk_intents(customer_request):
            if flag not in risk_flags:
                risk_flags.append(flag)

    if risk_flags:
        if proposal.resolution_type == ResolutionType.CUSTOMER_INFORMATION_REQUIRED:
            _add_error(
                "RISK_INTENT_CLARIFICATION_ONLY",
                f"Mandatory risk/escalation intent ({', '.join(risk_flags)}) cannot terminate as customer_information_required.",
            )
        if (
            not proposal.requires_human_review
            and proposal.resolution_type != ResolutionType.HUMAN_ESCALATION
        ):
            _add_error(
                "MANDATORY_HUMAN_REVIEW_MISSING",
                f"Mandatory human review is required for risk intent ({', '.join(risk_flags)}).",
            )

    # F. Clarification, missing_fields & null backend field validation (FIX 2 & FIX 5)
    successful_tools = {r.tool_name for r in tool_results if r.success}
    null_fields = _null_backend_fields(tool_results)
    requested_tokens = _requested_field_tokens(proposal)

    if (
        proposal.resolution_type == ResolutionType.CUSTOMER_INFORMATION_REQUIRED
        or proposal.missing_fields
    ):
        # Null backend field (e.g. transaction_ref=None) must not be requested as customer-missing info
        if null_fields and (
            any("transaction" in tok or tok in null_fields for tok in requested_tokens)
            or (
                "transaction_ref" in null_fields
                and proposal.resolution_type == ResolutionType.CUSTOMER_INFORMATION_REQUIRED
            )
        ):
            _add_error(
                "NULL_SYSTEM_FIELD_NOT_CUSTOMER_MISSING",
                "Backend record field (e.g. transaction_ref) is null/unavailable; do not ask the customer for system-missing data.",
            )

        # Check already-present evidence
        known_order_id = (issue_analysis.order_id if issue_analysis else None) or any(
            r.success and isinstance(r.data, dict) and r.data.get("order_id") for r in tool_results
        )
        if (
            any("order_id" in tok for tok in requested_tokens)
            and known_order_id
            and "get_order_details" in successful_tools
        ):
            _add_error(
                "UNJUSTIFIED_CLARIFICATION_ALREADY_IN_EVIDENCE",
                "order_id is already verified in investigation results.",
            )
        if any("payment" in tok for tok in requested_tokens):
            if "get_payment_status" in successful_tools:
                _add_error(
                    "UNJUSTIFIED_CLARIFICATION_ALREADY_IN_EVIDENCE",
                    "Payment details are already present in investigation results.",
                )
            elif known_order_id and "get_payment_status" not in executed_tools:
                _add_error(
                    "UNJUSTIFIED_CLARIFICATION_TOOL_AVAILABLE",
                    "Payment details can be fetched via get_payment_status before asking the customer.",
                )
        if any("delivery" in tok or "tracking" in tok for tok in requested_tokens):
            if "get_delivery_status" in successful_tools:
                _add_error(
                    "UNJUSTIFIED_CLARIFICATION_ALREADY_IN_EVIDENCE",
                    "Delivery details are already present in investigation results.",
                )
            elif known_order_id and "get_delivery_status" not in executed_tools:
                _add_error(
                    "UNJUSTIFIED_CLARIFICATION_TOOL_AVAILABLE",
                    "Delivery details can be fetched via get_delivery_status before asking the customer.",
                )

    if (
        issue_analysis is not None
        and issue_analysis.needs_clarification
        and proposal.resolution_type not in INFO_ONLY_TYPES | {ResolutionType.HUMAN_ESCALATION}
    ):
        _add_error(
            "CLARIFICATION_CONTRADICTION",
            "Cannot propose action review when customer clarification is required.",
        )

    if errors:
        return ProposalValidationResult(
            is_valid=False,
            validation_status=ValidationStatus.REJECTED,
            validation_errors=errors,
            validation_warnings=warnings,
            reason_codes=reason_codes,
            requires_human_review=True,
            review_reasons=["Proposal failed deterministic validation."],
            validated_proposal=None,
        )

    # G. Risk and escalation checks
    requires_review = proposal.requires_human_review
    if (
        risk_flags
        or proposal.risk_level == RiskLevel.HIGH
        or proposal.resolution_type in HIGH_RISK_TYPES
    ):
        requires_review = True
        review_reasons.append(
            f"High-risk or sensitive resolution type: {proposal.resolution_type.value}."
        )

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
        reason_codes=[],
        requires_human_review=requires_review,
        review_reasons=review_reasons,
        validated_proposal=final_proposal,
    )


def build_safe_escalation_fallback(
    session_id: str,
    issue_analysis: IssueAnalysis | None,
    tool_results: list[ToolResult],
    validation_errors: list[str],
    reason_codes: list[str],
    repair_attempts: int = 1,
) -> tuple[ResolutionProposal, ProposalValidationResult]:
    """Construct an explicit human_escalation fallback when original and repaired proposals fail."""
    intent = issue_analysis.primary_intent if issue_analysis else "support_request"
    missing = list(issue_analysis.missing_information) if issue_analysis else []
    valid_ev = [
        EvidenceReference(
            tool_name=r.tool_name,
            finding="Verified data retrieved." if r.success else f"{r.error_type}: {r.error}",
        )
        for r in tool_results
        if r.success or r.error_type in VALID_ERROR_EVIDENCE_TYPES
    ]
    msg = "I am escalating your request to a support specialist for review so we can handle it safely."
    if missing:
        msg += f" Please also share: {', '.join(missing)}."

    fallback = ResolutionProposal(
        proposal_id=f"prop_{session_id}_fallback",
        resolution_type=ResolutionType.HUMAN_ESCALATION,
        recommended_action=f"Escalate '{intent}' to a support specialist for manual review.",
        reason=f"Automatic proposal validation failed ({', '.join(reason_codes) or 'validation_error'}).",
        customer_message=msg,
        required_information=missing,
        evidence_references=valid_ev,
        policy_references=[],
        requires_human_review=True,
        risk_level=RiskLevel.HIGH,
    )
    validation = ProposalValidationResult(
        is_valid=True,
        validation_status=ValidationStatus.REQUIRES_REVIEW,
        validation_errors=validation_errors,
        validation_warnings=[
            "Fell back to explicit human_escalation after proposal validation failed."
        ],
        reason_codes=reason_codes,
        requires_human_review=True,
        review_reasons=["Explicit safe escalation fallback after proposal validation failure."],
        repair_attempts=repair_attempts,
        fallback_reason="proposal_validation_failed",
        validated_proposal=fallback,
    )
    return fallback, validation
