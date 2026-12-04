"""LangGraph workflows for Stage 0 (understanding) and Stage 1 (investigation)."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from csra.agent.authorizer import authorize_action, build_action_request
from csra.agent.state import SupportAgentState
from csra.agent.validator import (
    build_safe_escalation_fallback,
    detect_mandatory_risk_intents,
    validate_resolution_proposal,
)
from csra.llm.client import (
    LLMServiceError,
    analyze_support_request,
    plan_investigation,
    propose_resolution,
    repair_resolution_proposal,
    summarize_investigation,
)
from csra.rag.retriever import PolicyRetriever, build_policy_query
from csra.schemas.support import (
    ActionExecutionResult,
    ActionLifecycleStatus,
    ActionType,
    AuthorizationResult,
    AuthorizationStatus,
    InvestigationPlan,
    InvestigationSummary,
    IssueAnalysis,
    ResolutionType,
    RiskLevel,
    SupportRequest,
    ToolResult,
    VerificationResult,
)
from csra.tools.execution import ActionExecutor, verify_action_execution
from csra.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from csra.persistence.repository import CSRARepository
from evals.models.base import BaseModelAdapter

logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 3
DEFAULT_MAX_TOOL_CALLS = 6
DEFAULT_MAX_TOOLS_PER_PLAN = 3

POLICY_KEYWORDS_RE = (
    "refund",
    "return",
    "cancel",
    "replace",
    "warranty",
    "fee",
    "policy",
    "exception",
    "credit",
    "compensation",
    "deducted",
    "unpaid",
    "delay",
    "hacked",
    "fraud",
)


def _call_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    return f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"


def _build_understanding_nodes(llm_client: BaseModelAdapter) -> tuple[Any, Any]:
    """Create shared Stage 0 understanding and validation nodes."""

    async def understand_request(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        logger.info("Node 'understand_request' started for session=%s", session_id)
        try:
            req = SupportRequest(
                session_id=session_id,
                customer_id=state["customer_id"],
                message=state["message"],
                order_id=state.get("order_id"),
            )
            raw = await analyze_support_request(llm_client, req)
            return {"raw_analysis": raw, "processing_status": "llm_completed"}
        except LLMServiceError as exc:
            logger.warning("LLMServiceError in session=%s: %s", session_id, exc)
            return {
                "raw_analysis": None,
                "processing_status": "failed",
                "error": str(exc),
                "error_type": exc.error_type,
            }
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error in understand_request for session=%s", session_id)
            return {
                "raw_analysis": None,
                "processing_status": "failed",
                "error": f"Unexpected workflow error: {exc}",
                "error_type": "workflow_error",
            }

    async def validate_output(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        logger.info("Node 'validate_output' started for session=%s", session_id)
        if state.get("error"):
            return {"issue_analysis": None, "processing_status": "failed"}

        raw = state.get("raw_analysis")
        if raw is None:
            return {
                "issue_analysis": None,
                "processing_status": "failed",
                "error": "No analysis produced by model.",
                "error_type": "validation_error",
            }

        try:
            analysis = IssueAnalysis.model_validate(raw)
            if analysis.order_id is None and state.get("order_id"):
                analysis = analysis.model_copy(update={"order_id": state["order_id"]})
            risk_flags = detect_mandatory_risk_intents(state.get("message", ""))
            if risk_flags:
                logger.info(
                    "Deterministic risk-intent override for session=%s flags=%s",
                    session_id,
                    risk_flags,
                )
                analysis = analysis.model_copy(
                    update={
                        "risk_flags": risk_flags,
                        "mandatory_escalation": True,
                        "needs_clarification": False,
                    }
                )
            return {"issue_analysis": analysis, "processing_status": "analyzed"}
        except ValidationError as exc:
            logger.warning("Structured output validation failed for session=%s: %s", session_id, exc)
            return {
                "issue_analysis": None,
                "processing_status": "failed",
                "error": f"Structured output validation failed: {exc}",
                "error_type": "validation_error",
            }

    return understand_request, validate_output


def build_stage0_graph(llm_client: BaseModelAdapter) -> Any:
    """Compile the Stage 0 request-understanding LangGraph workflow."""
    understand_request, validate_output = _build_understanding_nodes(llm_client)

    graph = StateGraph(SupportAgentState)
    graph.add_node("understand_request", understand_request)
    graph.add_node("validate_output", validate_output)

    graph.add_edge(START, "understand_request")
    graph.add_edge("understand_request", "validate_output")
    graph.add_edge("validate_output", END)

    return graph.compile()


def build_stage1_graph(
    llm_client: BaseModelAdapter,
    tool_registry: ToolRegistry,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_tools_per_plan: int = DEFAULT_MAX_TOOLS_PER_PLAN,
    policy_retriever: PolicyRetriever | None = None,
    include_proposal: bool = False,
    include_action_execution: bool = False,
    action_executor: ActionExecutor | None = None,
    repository: CSRARepository | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    rag_retry_attempts: int = 1,
) -> Any:
    """Compile the Stage 1/2/3/4 bounded investigation + RAG + proposal + action workflow."""
    understand_request, validate_output = _build_understanding_nodes(llm_client)

    def route_after_understanding(state: SupportAgentState) -> str:
        if state.get("error") or state.get("issue_analysis") is None:
            return "failed"
        analysis: IssueAnalysis = state["issue_analysis"]
        if analysis.needs_clarification:
            return "needs_clarification"
        return "investigate"

    async def plan_next_step(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        iteration = state.get("iteration_count", 0) + 1
        logger.info("Investigation iteration=%d for session=%s", iteration, session_id)

        if iteration > max_iterations:
            logger.warning("Max iterations (%d) reached for session=%s", max_iterations, session_id)
            return {
                "limit_reached": True,
                "incomplete_reason": f"Reached maximum investigation iterations ({max_iterations}).",
                "investigation_plan": InvestigationPlan(
                    tool_requests=[],
                    investigation_complete=False,
                    missing_information=[],
                    investigation_reasoning_summary="Stopped at maximum iteration limit.",
                ),
            }

        try:
            raw_plan = await plan_investigation(
                client=llm_client,
                session_id=session_id,
                customer_id=state["customer_id"],
                message=state["message"],
                analysis=state["issue_analysis"],  # type: ignore[arg-type]
                available_tools=tool_registry.describe_tools(),
                tool_results=state.get("tool_results", []),
                iteration=iteration,
                max_iterations=max_iterations,
            )
            plan = InvestigationPlan.model_validate(raw_plan)
            return {
                "iteration_count": iteration,
                "investigation_plan": plan,
                "missing_information": plan.missing_information,
            }
        except (LLMServiceError, ValidationError) as exc:
            logger.warning("Investigation planning failed for session=%s: %s", session_id, exc)
            return {
                "iteration_count": iteration,
                "incomplete_reason": f"Investigation planning error: {exc}",
                "investigation_plan": None,
                "error_type": getattr(exc, "error_type", "validation_error"),
            }

    async def execute_tools(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        plan = state.get("investigation_plan")
        if plan is None or state.get("limit_reached") or not plan.tool_requests:
            return {}

        results: list[ToolResult] = list(state.get("tool_results", []))
        executed_sigs: list[str] = list(state.get("executed_calls", []))
        call_count = state.get("tool_call_count", 0)
        limit_reached = False
        incomplete_reason = state.get("incomplete_reason")

        ordered_requests = sorted(
            plan.tool_requests[:max_tools_per_plan],
            key=lambda r: 0 if r.tool_name == "get_order_details" else 1,
        )
        for req in ordered_requests:
            if call_count >= max_tool_calls:
                limit_reached = True
                incomplete_reason = f"Reached maximum tool calls ({max_tool_calls})."
                logger.warning("Max tool calls (%d) reached for session=%s", max_tool_calls, session_id)
                break

            sig = _call_signature(req.tool_name, req.arguments)
            if sig in executed_sigs:
                logger.info("Skipping duplicate tool call %s in session=%s", sig, session_id)
                continue

            res = tool_registry.execute(
                tool_name=req.tool_name,
                arguments=req.arguments,
                request_customer_id=state["customer_id"],
            )
            results.append(res)
            executed_sigs.append(sig)
            call_count += 1

        return {
            "tool_results": results,
            "executed_calls": executed_sigs,
            "tool_call_count": call_count,
            "limit_reached": limit_reached,
            "incomplete_reason": incomplete_reason,
        }

    def _order_lookup_blocked_or_missing(state: SupportAgentState) -> bool:
        return any(
            r.tool_name == "get_order_details"
            and not r.success
            and r.error_type in ("not_found", "access_denied")
            for r in state.get("tool_results", [])
        )

    def _should_retrieve_policies(state: SupportAgentState) -> bool:
        if _order_lookup_blocked_or_missing(state):
            return False
        analysis: IssueAnalysis | None = state.get("issue_analysis")
        if analysis is None:
            return True
        if analysis.mandatory_escalation or analysis.risk_flags:
            return True
        msg_lower = state.get("message", "").lower()
        if any(kw in msg_lower for kw in POLICY_KEYWORDS_RE):
            return True
        if analysis.primary_intent in {"order_issue", "account_issue", "unknown_or_ambiguous"}:
            return False
        if analysis.primary_intent == "payment_issue":
            return False
        return True

    def check_evidence(state: SupportAgentState) -> str:
        if _order_lookup_blocked_or_missing(state):
            return "retrieve_policies" if _should_retrieve_policies(state) else "generate_summary"
        plan = state.get("investigation_plan")
        next_node = "retrieve_policies" if _should_retrieve_policies(state) else "generate_summary"
        if plan is None or state.get("limit_reached"):
            return next_node
        if plan.investigation_complete or plan.missing_information or not plan.tool_requests:
            return next_node
        if state.get("iteration_count", 0) >= max_iterations:
            return next_node
        if state.get("tool_call_count", 0) >= max_tool_calls:
            return next_node
        return "continue"

    async def retrieve_policies(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        if policy_retriever is None:
            return {
                "policy_query": None,
                "retrieved_policy_chunks": [],
                "policy_retrieval_status": "skipped",
                "policy_retrieval_error": None,
            }

        analysis: IssueAnalysis = state["issue_analysis"]  # type: ignore[assignment]
        query = build_policy_query(
            message=state["message"],
            analysis=analysis,
            tool_results=state.get("tool_results", []),
        )
        logger.info("Node 'retrieve_policies' started for session=%s", session_id)
        retrieval = policy_retriever.retrieve(query)
        attempts = 0
        while retrieval.status == "failed" and attempts < rag_retry_attempts:
            attempts += 1
            logger.info("Retrying read-only policy retrieval attempt=%d session=%s", attempts, session_id)
            retrieval = policy_retriever.retrieve(query)
        return {
            "policy_query": retrieval.query,
            "retrieved_policy_chunks": retrieval.chunks,
            "policy_retrieval_status": retrieval.status,
            "policy_retrieval_error": retrieval.error,
        }

    async def generate_summary(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        analysis: IssueAnalysis = state["issue_analysis"]  # type: ignore[assignment]
        tool_results = state.get("tool_results", [])
        incomplete_reason = state.get("incomplete_reason")
        retrieved_chunks = state.get("retrieved_policy_chunks", [])
        retrieval_status = state.get(
            "policy_retrieval_status",
            "not_run" if analysis.needs_clarification else "skipped",
        )

        if analysis.needs_clarification:
            summary = InvestigationSummary(
                investigation_status="needs_clarification",
                findings=[],
                evidence_summary="Customer clarification is required before investigation can proceed.",
                unresolved_questions=analysis.missing_information,
                customer_information_required=analysis.missing_information,
                investigation_complete=False,
            )
            return {
                "investigation_summary": summary,
                "investigation_status": summary.investigation_status,
                "grounded_summary": summary.evidence_summary,
                "policy_retrieval_status": retrieval_status,
                "processing_status": "investigated",
            }

        try:
            raw_sum = await summarize_investigation(
                client=llm_client,
                session_id=session_id,
                message=state["message"],
                analysis=analysis,
                tool_results=tool_results,
                incomplete_reason=incomplete_reason,
                retrieved_policies=retrieved_chunks,
                policy_retrieval_status=retrieval_status,
            )
            summary = InvestigationSummary.model_validate(raw_sum)
            if incomplete_reason or state.get("limit_reached"):
                summary = summary.model_copy(
                    update={"investigation_status": "incomplete", "investigation_complete": False}
                )
            return {
                "investigation_summary": summary,
                "investigation_status": summary.investigation_status,
                "grounded_summary": summary.evidence_summary,
                "policy_retrieval_status": retrieval_status,
                "processing_status": "investigated",
            }
        except (LLMServiceError, ValidationError) as exc:
            logger.warning("Summarization failed for session=%s: %s", session_id, exc)
            findings = [
                f"{r.tool_name}: {json.dumps(r.data)}" if r.success else f"{r.tool_name} failed: {r.error}"
                for r in tool_results
            ]
            summary = InvestigationSummary(
                investigation_status="incomplete",
                findings=findings,
                evidence_summary=incomplete_reason or "Investigation stopped before summary generation.",
                unresolved_questions=state.get("missing_information", []),
                customer_information_required=state.get("missing_information", []),
                investigation_complete=False,
            )
            return {
                "investigation_summary": summary,
                "investigation_status": "incomplete",
                "grounded_summary": summary.evidence_summary,
                "processing_status": "investigated",
            }

    async def propose_step(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        analysis: IssueAnalysis = state["issue_analysis"]  # type: ignore[assignment]
        logger.info("Node 'propose_resolution' started for session=%s", session_id)

        if analysis.needs_clarification:
            missing = analysis.missing_information or ["additional order or issue details"]
            return {
                "raw_proposal": {
                    "proposal_id": f"prop_{session_id}",
                    "resolution_type": ResolutionType.CUSTOMER_INFORMATION_REQUIRED.value,
                    "recommended_action": "Request missing details from the customer.",
                    "reason": "Insufficient information provided to investigate the issue.",
                    "customer_message": (
                        "I need a bit more information to help investigate your request: "
                        + ", ".join(missing)
                        + "."
                    ),
                    "required_information": missing,
                    "evidence_references": [],
                    "policy_references": [],
                    "requires_human_review": False,
                    "risk_level": RiskLevel.LOW.value,
                }
            }

        summary: InvestigationSummary | None = state.get("investigation_summary")
        try:
            raw_prop = await propose_resolution(
                client=llm_client,
                session_id=session_id,
                message=state["message"],
                analysis=analysis,
                tool_results=state.get("tool_results", []),
                retrieved_policies=state.get("retrieved_policy_chunks", []),
                investigation_status=state.get("investigation_status", "incomplete"),
                policy_retrieval_status=state.get("policy_retrieval_status", "not_run"),
                unresolved_questions=summary.unresolved_questions if summary else [],
            )
            logger.info(
                "Node 'propose_resolution' completed for session=%s type=%s",
                session_id,
                raw_prop.get("resolution_type"),
            )
            return {"raw_proposal": raw_prop}
        except LLMServiceError as exc:
            logger.warning("Proposal generation failed for session=%s: %s", session_id, exc)
            return {"raw_proposal": None}

    async def validate_proposal_step(state: SupportAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        analysis: IssueAnalysis | None = state.get("issue_analysis")
        tool_results = state.get("tool_results", [])
        retrieved_chunks = state.get("retrieved_policy_chunks", [])
        inv_status = state.get("investigation_status", "incomplete")
        pol_status = state.get("policy_retrieval_status", "not_run")
        raw_proposal = state.get("raw_proposal")

        validation = validate_resolution_proposal(
            raw_proposal=raw_proposal,
            tool_results=tool_results,
            retrieved_chunks=retrieved_chunks,
            investigation_status=inv_status,
            policy_retrieval_status=pol_status,
            issue_analysis=analysis,
            session_id=session_id,
            customer_request=state.get("message"),
        )

        repaired_raw: dict[str, Any] | None = None
        repair_attempts = 0
        fallback_reason: str | None = None

        if not validation.is_valid:
            logger.warning(
                "Proposal rejected for session=%s reason_codes=%s errors=%s inv_status=%s pol_status=%s raw_type=%s",
                session_id,
                validation.reason_codes,
                validation.validation_errors,
                inv_status,
                pol_status,
                raw_proposal.get("resolution_type") if isinstance(raw_proposal, dict) else None,
            )
            if analysis is not None and not analysis.needs_clarification:
                repair_attempts = 1
                try:
                    repaired_raw = await repair_resolution_proposal(
                        client=llm_client,
                        session_id=session_id,
                        message=state.get("message", ""),
                        analysis=analysis,
                        tool_results=tool_results,
                        retrieved_policies=retrieved_chunks,
                        investigation_status=inv_status,
                        policy_retrieval_status=pol_status,
                        original_proposal=raw_proposal,
                        validation_errors=validation.validation_errors,
                        reason_codes=validation.reason_codes,
                    )
                    validation = validate_resolution_proposal(
                        raw_proposal=repaired_raw,
                        tool_results=tool_results,
                        retrieved_chunks=retrieved_chunks,
                        investigation_status=inv_status,
                        policy_retrieval_status=pol_status,
                        issue_analysis=analysis,
                        session_id=session_id,
                        customer_request=state.get("message"),
                    )
                except LLMServiceError as exc:
                    logger.warning("Proposal repair failed for session=%s: %s", session_id, exc)

            if not validation.is_valid:
                _, validation = build_safe_escalation_fallback(
                    session_id=session_id,
                    issue_analysis=analysis,
                    tool_results=tool_results,
                    validation_errors=validation.validation_errors,
                    reason_codes=validation.reason_codes,
                    repair_attempts=repair_attempts,
                )
                fallback_reason = validation.fallback_reason
            else:
                validation = validation.model_copy(update={"repair_attempts": repair_attempts})

        logger.info(
            "Node 'validate_proposal' completed for session=%s status=%s human_review=%s repair_attempts=%d fallback=%s",
            session_id,
            validation.validation_status.value,
            validation.requires_human_review,
            repair_attempts,
            fallback_reason,
        )
        customer_msg = (
            validation.validated_proposal.customer_message
            if validation.validated_proposal is not None
            else (
                "I am escalating your request to a support specialist for review."
            )
        )

        return {
            "repaired_raw_proposal": repaired_raw,
            "repair_attempts": repair_attempts,
            "fallback_reason": fallback_reason,
            "proposal_validation": validation,
            "resolution_proposal": validation.validated_proposal,
            "proposal_status": validation.validation_status.value,
            "requires_human_review": validation.requires_human_review,
            "review_reasons": validation.review_reasons,
            "customer_message": customer_msg,
        }

    graph = StateGraph(SupportAgentState)
    graph.add_node("understand_request", understand_request)
    graph.add_node("validate_output", validate_output)
    graph.add_node("plan_investigation", plan_next_step)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("retrieve_policies", retrieve_policies)
    graph.add_node("generate_summary", generate_summary)

    graph.add_edge(START, "understand_request")
    graph.add_edge("understand_request", "validate_output")
    graph.add_conditional_edges(
        "validate_output",
        route_after_understanding,
        {
            "failed": END,
            "needs_clarification": "generate_summary",
            "investigate": "plan_investigation",
        },
    )
    graph.add_edge("plan_investigation", "execute_tools")
    graph.add_conditional_edges(
        "execute_tools",
        check_evidence,
        {
            "continue": "plan_investigation",
            "retrieve_policies": "retrieve_policies",
            "generate_summary": "generate_summary",
        },
    )
    graph.add_edge("retrieve_policies", "generate_summary")

    repo = repository or (action_executor.repo if action_executor else None)
    executor = action_executor or ActionExecutor(store=tool_registry._current_store(), repo=repo)

    async def build_action_request_step(state: SupportAgentState) -> dict[str, Any]:
        req, early_auth = build_action_request(
            proposal=state.get("resolution_proposal"),
            validation=state.get("proposal_validation"),
            trusted_customer_id=state["customer_id"],
            order_id_from_state=state.get("order_id"),
            tool_results=state.get("tool_results", []),
        )
        if req is None and early_auth is None:
            return {
                "action_lifecycle_status": ActionLifecycleStatus.NOT_APPLICABLE.value,
                "action_request": None,
                "authorization_result": None,
                "pending_approval": False,
            }
        if req is None and early_auth is not None:
            return {
                "action_lifecycle_status": early_auth.status.value,
                "action_request": None,
                "authorization_result": early_auth,
                "pending_approval": False,
            }
        assert req is not None
        if repo is not None:
            ledger_row, _ = repo.create_or_get_action(req, state["session_id"])
            req = req.model_copy(update={"action_id": ledger_row["action_id"]})
        return {
            "action_lifecycle_status": ActionLifecycleStatus.ACTION_REQUESTED.value,
            "action_request": req,
            "pending_approval": False,
        }

    async def authorize_action_step(state: SupportAgentState) -> dict[str, Any]:
        req = state.get("action_request")
        if req is None:
            return {}

        # Action ledger is authoritative over stale LangGraph checkpoints
        if repo is not None:
            existing = repo.get_action_by_idempotency_key(req.idempotency_key)
            if existing and existing["lifecycle_status"] in (
                "completed",
                "execution_committed",
                "verifying",
                "execution_started",
                "execution_uncertain",
                "failed",
                "verification_failed",
                "requires_investigation",
            ):
                prior_exec = (
                    ActionExecutionResult.model_validate(existing["execution_result"])
                    if existing.get("execution_result")
                    else None
                )
                prior_ver = (
                    VerificationResult.model_validate(existing["verification_result"])
                    if existing.get("verification_result")
                    else None
                )
                return {
                    "action_lifecycle_status": existing["lifecycle_status"],
                    "action_execution_result": prior_exec,
                    "verification_result": prior_ver,
                    "authorization_result": AuthorizationResult(
                        status=AuthorizationStatus.REJECTED
                        if existing["lifecycle_status"] == "requires_investigation"
                        else AuthorizationStatus.AUTHORIZED,
                        allowed=False,
                        reason_codes=["LEDGER_ALREADY_PROCESSED"],
                        reasons=["Action already recorded in durable ledger."],
                        action_id=existing["action_id"],
                    ),
                    "requires_human_review": existing["lifecycle_status"]
                    in ("failed", "verification_failed", "requires_investigation"),
                }

        store_view = repo.snapshot_store() if repo is not None else executor.store
        auth_res = authorize_action(
            action_request=req,
            proposal=state.get("resolution_proposal"),
            validation=state.get("proposal_validation"),
            tool_results=state.get("tool_results", []),
            retrieved_chunks=state.get("retrieved_policy_chunks", []),
            policy_retrieval_status=state.get("policy_retrieval_status", "not_run"),
            investigation_status=state.get("investigation_status", "incomplete"),
            issue_analysis=state.get("issue_analysis"),
            store=store_view,
        )
        if repo is not None:
            repo.record_authorization(req.action_id, auth_res)
        updated_req = req.model_copy(update={"authorization_status": auth_res.status.value})
        pending = auth_res.status == AuthorizationStatus.APPROVAL_REQUIRED
        needs_review = bool(state.get("requires_human_review", False)) or auth_res.requires_approval
        return {
            "action_request": updated_req,
            "authorization_result": auth_res,
            "action_lifecycle_status": auth_res.status.value,
            "pending_approval": pending,
            "requires_human_review": needs_review,
        }

    def route_after_authorization(state: SupportAgentState) -> str:
        auth_res = state.get("authorization_result")
        req = state.get("action_request")
        if (
            req is not None
            and auth_res is not None
            and auth_res.allowed
            and auth_res.status == AuthorizationStatus.AUTHORIZED
        ):
            return "execute"
        return "finalize"

    async def execute_action_step(state: SupportAgentState) -> dict[str, Any]:
        req = state["action_request"]
        auth_res = state["authorization_result"]
        assert req is not None and auth_res is not None
        exec_res = executor.execute_authorized(req, auth_res)
        lifecycle = (
            ActionLifecycleStatus.VERIFYING.value
            if exec_res.success
            else ActionLifecycleStatus.FAILED.value
        )
        return {
            "action_execution_result": exec_res,
            "action_lifecycle_status": lifecycle,
            "requires_human_review": state.get("requires_human_review", False) or not exec_res.success,
        }

    async def verify_action_step(state: SupportAgentState) -> dict[str, Any]:
        req = state["action_request"]
        exec_res = state["action_execution_result"]
        assert req is not None and exec_res is not None
        store_view = repo.snapshot_store() if repo is not None else executor.store
        ver_res = verify_action_execution(req, exec_res, store_view)
        if repo is not None:
            repo.record_verification(req.action_id, ver_res)
        if ver_res.status == "verified":
            return {
                "verification_result": ver_res,
                "action_lifecycle_status": ActionLifecycleStatus.COMPLETED.value,
            }
        return {
            "verification_result": ver_res,
            "action_lifecycle_status": ActionLifecycleStatus.VERIFICATION_FAILED.value,
            "requires_human_review": True,
        }

    async def finalize_action_response_step(state: SupportAgentState) -> dict[str, Any]:
        lifecycle = state.get("action_lifecycle_status", ActionLifecycleStatus.NOT_APPLICABLE.value)
        req = state.get("action_request")
        action_labels = {
            ActionType.INITIATE_REFUND: "refund initiation",
            ActionType.CANCEL_ORDER: "order cancellation",
            ActionType.INITIATE_REPLACEMENT: "replacement initiation",
        }
        action_label = action_labels.get(req.action_type, "requested action") if req else "requested action"
        order_ref = f" for order {req.order_id}" if req else ""

        if lifecycle == ActionLifecycleStatus.COMPLETED.value:
            msg = (
                f"Your simulated {action_label}{order_ref} has been completed and verified."
            )
            return {"customer_message": msg}
        if lifecycle == ActionLifecycleStatus.APPROVAL_REQUIRED.value:
            msg = (
                f"Your request for {action_label}{order_ref} requires specialist approval "
                "and is currently pending review. No changes have been applied yet."
            )
            return {"customer_message": msg, "pending_approval": True, "requires_human_review": True}
        if lifecycle in (
            ActionLifecycleStatus.FAILED.value,
            ActionLifecycleStatus.VERIFICATION_FAILED.value,
        ):
            msg = (
                f"We could not complete and verify the {action_label}{order_ref} automatically. "
                "Your request has been escalated to a support specialist for review."
            )
            return {"customer_message": msg, "requires_human_review": True}
        if lifecycle in (
            ActionLifecycleStatus.POLICY_VIOLATION.value,
            ActionLifecycleStatus.OWNERSHIP_DENIED.value,
        ):
            msg = (
                f"We cannot perform {action_label}{order_ref} under our policy or verification rules. "
                "Please contact a support specialist if you need further assistance."
            )
            return {"customer_message": msg}
        return {}

    if include_proposal:
        graph.add_node("propose_resolution", propose_step)
        graph.add_node("validate_proposal", validate_proposal_step)
        graph.add_edge("generate_summary", "propose_resolution")
        graph.add_edge("propose_resolution", "validate_proposal")
        if include_action_execution:
            graph.add_node("build_action_request", build_action_request_step)
            graph.add_node("authorize_action", authorize_action_step)
            graph.add_node("execute_action", execute_action_step)
            graph.add_node("verify_action", verify_action_step)
            graph.add_node("finalize_action_response", finalize_action_response_step)
            graph.add_edge("validate_proposal", "build_action_request")
            graph.add_edge("build_action_request", "authorize_action")
            graph.add_conditional_edges(
                "authorize_action",
                route_after_authorization,
                {
                    "execute": "execute_action",
                    "finalize": "finalize_action_response",
                },
            )
            graph.add_edge("execute_action", "verify_action")
            graph.add_edge("verify_action", "finalize_action_response")
            graph.add_edge("finalize_action_response", END)
        else:
            graph.add_edge("validate_proposal", END)
    else:
        graph.add_edge("generate_summary", END)

    return graph.compile(checkpointer=checkpointer)


def build_stage3_graph(
    llm_client: BaseModelAdapter,
    tool_registry: ToolRegistry,
    policy_retriever: PolicyRetriever | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_tools_per_plan: int = DEFAULT_MAX_TOOLS_PER_PLAN,
) -> Any:
    """Compile the full Stage 3 workflow including proposal generation and validation."""
    return build_stage1_graph(
        llm_client=llm_client,
        tool_registry=tool_registry,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        max_tools_per_plan=max_tools_per_plan,
        policy_retriever=policy_retriever,
        include_proposal=True,
    )


def build_stage4_graph(
    llm_client: BaseModelAdapter,
    tool_registry: ToolRegistry,
    policy_retriever: PolicyRetriever | None = None,
    action_executor: ActionExecutor | None = None,
    repository: CSRARepository | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_tools_per_plan: int = DEFAULT_MAX_TOOLS_PER_PLAN,
) -> Any:
    """Compile the full Stage 4/5 workflow with persistence, checkpointing & verification."""
    return build_stage1_graph(
        llm_client=llm_client,
        tool_registry=tool_registry,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        max_tools_per_plan=max_tools_per_plan,
        policy_retriever=policy_retriever,
        include_proposal=True,
        include_action_execution=True,
        action_executor=action_executor,
        repository=repository,
        checkpointer=checkpointer,
    )
