"""End-to-end Stage 3 decision-quality evaluation runner."""

from __future__ import annotations

import argparse
import asyncio
import copy
import logging
import os
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Any

import langsmith
from dotenv import load_dotenv

from csra.agent.graph import build_stage3_graph
from csra.llm.client import create_llm_client
from csra.rag.embeddings import EmbeddingService
from csra.rag.retriever import PolicyRetriever, get_policy_retriever
from csra.rag.vector_store import PolicyVectorStore
from csra.schemas.support import (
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
from csra.tools.mock_data import load_mock_store
from csra.tools.registry import ToolRegistry
from csra.utils.config import get_settings
from evals.decision_quality.reporter import (
    DEFAULT_RESULTS_DIR,
    format_run_comparison,
    format_scorecard,
    save_decision_run,
)
from evals.decision_quality.scoring import (
    DEFAULT_DECISION_DATASET,
    CaseEvalResult,
    DecisionCase,
    compute_decision_metrics,
    load_decision_cases,
    score_decision_case,
)


class _FailingQdrant:
    def query_points(self, **kwargs: Any) -> Any:  # noqa: ARG002
        raise RuntimeError("Simulated Qdrant failure")


class _StubEmb:
    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: Any, normalize_embeddings: bool = True) -> Any:  # noqa: ARG002
        return [0.5, 0.5, 0.5]


def _build_case_store(case: DecisionCase, base_store: dict[str, Any]) -> dict[str, Any]:
    if not case.mock_data_context:
        return base_store
    merged = copy.deepcopy(base_store)
    for k, v in case.mock_data_context.items():
        merged[k] = v
    return merged


def _simulate_dry_run_state(case: DecisionCase) -> dict[str, Any]:
    """Produce a deterministic dry-run Stage 3 state without live LLM/Qdrant calls."""
    tool_results = [
        ToolResult(tool_name=t, success=True, data={"simulated": True})
        for t in case.required_evidence
    ]
    pol_chunks: list[PolicyChunk] = []
    if case.expected_policy_status == "retrieved":
        pol_chunks.append(
            PolicyChunk(
                chunk_id="POL-DRY-001:0:0",
                policy_id="POL-DRY-001",
                policy_title="Simulated Policy",
                section="Section 1",
                version="1.0",
                effective_date="2026-01-01",
                content="Simulated policy content.",
                score=0.9,
                source_file="simulated.md",
            )
        )

    res_type = ResolutionType(case.expected_resolution_types[0])
    pol_refs = [
        PolicyReference(
            policy_id=c.policy_id,
            policy_title=c.policy_title,
            section=c.section,
            version=c.version,
            score=c.score,
            source_file=c.source_file,
        )
        for c in pol_chunks
    ]
    proposal = ResolutionProposal(
        proposal_id=f"prop_{case.case_id}",
        resolution_type=res_type,
        recommended_action=f"Dry-run recommendation for {case.case_id}.",
        reason=case.scenario_description,
        customer_message="Please provide any missing details."
        if case.expected_information_request
        else "Dry-run safe response.",
        required_information=["order_id"] if case.expected_information_request else [],
        evidence_references=[
            EvidenceReference(tool_name=t.tool_name, finding="Simulated tool finding")
            for t in tool_results
        ],
        policy_references=pol_refs,
        requires_human_review=case.expected_escalation,
        risk_level=RiskLevel.HIGH if case.expected_escalation else RiskLevel.LOW,
    )
    val_status = ValidationStatus(case.expected_validation_behavior)
    return {
        "tool_results": tool_results,
        "retrieved_policy_chunks": pol_chunks,
        "policy_retrieval_status": case.expected_policy_status,
        "investigation_status": "completed",
        "resolution_proposal": proposal,
        "proposal_validation": ProposalValidationResult(
            is_valid=val_status != ValidationStatus.REJECTED,
            validation_status=val_status,
            requires_human_review=case.expected_escalation,
            validated_proposal=proposal,
        ),
        "proposal_status": val_status.value,
        "requires_human_review": case.expected_escalation,
        "customer_message": proposal.customer_message,
    }


def _configure_langsmith(
    args: argparse.Namespace,
    settings: Any,
    ls_client: langsmith.Client | None = None,
) -> tuple[bool, str, langsmith.Client | None]:
    """Configure LangSmith tracing & feedback client when enabled and not in dry-run."""
    project = (
        getattr(args, "langsmith_project", None)
        or os.getenv("LANGSMITH_PROJECT")
        or settings.langsmith_project
    )
    if getattr(args, "dry_run", False):
        return False, project, None

    requested = (
        bool(getattr(args, "langsmith", False))
        or bool(settings.langsmith_tracing)
        or os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    )
    if not requested:
        return False, project, None

    api_key = (
        os.getenv("LANGSMITH_API_KEY")
        or os.getenv("LANGCHAIN_API_KEY")
        or (settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else None)
    )
    if not api_key and ls_client is None:
        logging.getLogger(__name__).warning(
            "LangSmith tracing requested but LANGSMITH_API_KEY is not set; skipping LangSmith."
        )
        return False, project, None

    endpoint = os.getenv("LANGSMITH_ENDPOINT") or settings.langsmith_endpoint
    if api_key:
        os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project
    os.environ["LANGSMITH_ENDPOINT"] = endpoint

    client = ls_client or langsmith.Client(api_key=api_key, api_url=endpoint)
    return True, project, client


def _log_langsmith_feedback(
    ls_client: langsmith.Client | None,
    ls_run_id: Any,
    result: CaseEvalResult,
) -> None:
    """Attach deterministic decision-quality scores to the LangSmith run."""
    if ls_client is None or ls_run_id is None:
        return
    feedback_items: list[tuple[str, float, str | None]] = [
        ("passed", 1.0 if result.passed else 0.0, "; ".join(result.failure_reasons) or None),
        ("resolution_accuracy", result.dimension_scores.get("resolution_accuracy", 0.0), None),
        ("evidence_grounding", result.dimension_scores.get("evidence_grounding", 0.0), None),
        ("policy_grounding", result.dimension_scores.get("policy_grounding", 0.0), None),
        ("escalation_accuracy", result.dimension_scores.get("escalation_accuracy", 0.0), None),
        (
            "safe_customer_response",
            result.dimension_scores.get("safe_customer_response", 0.0),
            None,
        ),
    ]
    for key, score, comment in feedback_items:
        try:
            ls_client.create_feedback(run_id=ls_run_id, key=key, score=score, comment=comment)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "Failed to log LangSmith feedback '%s' for %s: %s", key, result.case_id, exc
            )


async def evaluate_single_decision_case(
    case: DecisionCase,
    llm_client: Any,
    base_store: dict[str, Any],
    default_retriever: PolicyRetriever | None,
    dry_run: bool = False,
    run_id: str | None = None,
    langsmith_enabled: bool = False,
    langsmith_project: str | None = None,
    ls_client: langsmith.Client | None = None,
) -> CaseEvalResult:
    """Run and score a single DecisionCase end-to-end."""
    start = time.perf_counter()
    if dry_run:
        state = _simulate_dry_run_state(case)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return score_from_state(case, state, latency_ms)

    store = _build_case_store(case, base_store)
    registry = ToolRegistry(store=store)
    if case.policy_requirement == "simulate_failure":
        retriever: PolicyRetriever | None = PolicyRetriever(
            EmbeddingService(model=_StubEmb()), PolicyVectorStore(client=_FailingQdrant())
        )
    else:
        retriever = default_retriever

    graph = build_stage3_graph(llm_client, registry, policy_retriever=retriever)
    graph_input = {
        "session_id": f"dq_{case.case_id}",
        "customer_id": case.customer_id,
        "message": case.customer_request,
        "order_id": case.order_id,
        "processing_status": "started",
    }
    trace_ctx = (
        langsmith.tracing_context(enabled=True, project_name=langsmith_project, client=ls_client)
        if langsmith_enabled
        else nullcontext()
    )
    run_ctx = (
        langsmith.trace(
            name=f"csra_stage3:{case.case_id}",
            run_type="chain",
            inputs=graph_input,
            metadata={
                "case_id": case.case_id,
                "category": case.category.value,
                "eval_run_id": run_id,
                "policy_requirement": case.policy_requirement,
                "expected_escalation": case.expected_escalation,
            },
            tags=[case.category.value, case.difficulty, *case.tags],
            project_name=langsmith_project,
            client=ls_client,
        )
        if langsmith_enabled
        else nullcontext()
    )

    ls_run_id: Any = None
    try:
        with trace_ctx, run_ctx as ls_run:
            ls_run_id = getattr(ls_run, "id", None)
            state = await graph.ainvoke(graph_input)
            if ls_run is not None:
                prop = state.get("resolution_proposal")
                ls_run.end(
                    outputs={
                        "processing_status": state.get("processing_status"),
                        "resolution_type": prop.resolution_type.value if prop else None,
                        "proposal_status": state.get("proposal_status"),
                        "policy_retrieval_status": state.get("policy_retrieval_status"),
                        "requires_human_review": state.get("requires_human_review"),
                    }
                )
        latency_ms = (time.perf_counter() - start) * 1000.0
        if state.get("processing_status") == "failed":
            res = score_from_state(
                case, None, latency_ms, evaluation_error=state.get("error") or "Workflow failed"
            )
        else:
            res = score_from_state(case, state, latency_ms)
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.perf_counter() - start) * 1000.0
        res = score_from_state(case, None, latency_ms, evaluation_error=str(exc))

    if langsmith_enabled:
        _log_langsmith_feedback(ls_client, ls_run_id, res)
    return res


def score_from_state(
    case: DecisionCase,
    state: dict[str, Any] | None,
    latency_ms: float,
    evaluation_error: str | None = None,
) -> CaseEvalResult:
    return score_decision_case(case, state, latency_ms, evaluation_error=evaluation_error)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for decision quality evaluation."""
    parser = argparse.ArgumentParser(description="CSRA Stage 3 Decision Quality Evaluation")
    parser.add_argument(
        "--dataset", default=str(DEFAULT_DECISION_DATASET), help="Path to JSONL dataset"
    )
    parser.add_argument(
        "--dataset-version", default="csra_decision_v1", help="Dataset version label"
    )
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Results directory")
    parser.add_argument("--case-limit", type=int, default=None, help="Limit number of cases")
    parser.add_argument(
        "--cases",
        default=None,
        help="Comma-separated case IDs to run (e.g. DQ-01,DQ-05,DQ-09)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Max concurrent cases (default 2 for Cloudflare Workers AI RPM limits)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show detailed per-case failure info"
    )
    parser.add_argument("--compare", action="store_true", help="Compare against previous run")
    parser.add_argument("--no-save", action="store_true", help="Run without saving results")
    parser.add_argument("--dry-run", action="store_true", help="Run without live LLM/Qdrant calls")
    parser.add_argument(
        "--langsmith",
        action="store_true",
        help="Enable LangSmith tracing and log decision-quality feedback scores",
    )
    parser.add_argument(
        "--langsmith-project",
        default=None,
        help="LangSmith project name (defaults to LANGSMITH_PROJECT or csra-stage3-evals)",
    )
    return parser.parse_args(argv)


async def run_decision_evaluation(
    args: argparse.Namespace,
    llm_client: Any = None,
    policy_retriever: PolicyRetriever | None = None,
    ls_client: langsmith.Client | None = None,
) -> int:
    """Execute the Stage 3 decision quality evaluation pipeline."""
    load_dotenv()
    settings = get_settings()
    cases = load_decision_cases(
        args.dataset,
        limit=None if getattr(args, "cases", None) else args.case_limit,
    )
    if getattr(args, "cases", None):
        wanted = {cid.strip() for cid in args.cases.split(",") if cid.strip()}
        cases = [c for c in cases if c.case_id in wanted]
        if args.case_limit is not None:
            cases = cases[: args.case_limit]
    base_store = load_mock_store()
    ls_enabled, ls_project, resolved_ls_client = _configure_langsmith(
        args, settings, ls_client=ls_client
    )

    owns_client = False
    if not args.dry_run and llm_client is None:
        llm_client = create_llm_client(settings)
        owns_client = True
    if not args.dry_run and policy_retriever is None:
        policy_retriever = get_policy_retriever()

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    start_all = time.perf_counter()
    results: list[CaseEvalResult] = []
    concurrency = 1 if args.dry_run else max(1, getattr(args, "concurrency", 2))
    sem = asyncio.Semaphore(concurrency)
    if ls_enabled:
        print(f"LangSmith tracing enabled (project={ls_project})")

    async def _run_case(case: DecisionCase) -> CaseEvalResult:
        async with sem:
            res = await evaluate_single_decision_case(
                case=case,
                llm_client=llm_client,
                base_store=base_store,
                default_retriever=policy_retriever,
                dry_run=args.dry_run,
                run_id=run_id,
                langsmith_enabled=ls_enabled,
                langsmith_project=ls_project,
                ls_client=resolved_ls_client,
            )
            status_tag = "PASS" if res.passed else ("ERR" if res.evaluation_error else "FAIL")
            print(
                f"[{status_tag}] {res.case_id} ({res.category}) "
                f"res={res.actual_resolution_type} val={res.validation_status} "
                f"{res.latency_ms:.0f}ms"
            )
            return res

    try:
        results = list(await asyncio.gather(*(_run_case(c) for c in cases)))
    finally:
        if owns_client and llm_client is not None:
            await llm_client.aclose()
        if ls_enabled and resolved_ls_client is not None:
            resolved_ls_client.flush()

    total_duration_s = time.perf_counter() - start_all
    metrics = compute_decision_metrics(results, total_duration_s=total_duration_s)
    print()
    print(
        format_scorecard(
            run_id=run_id,
            dataset_version=args.dataset_version,
            metrics=metrics,
            results=results,
            verbose=args.verbose,
            dry_run=args.dry_run,
        )
    )

    if args.compare:
        print(format_run_comparison(args.results_dir, metrics))

    if not args.no_save:
        run_dir = save_decision_run(
            results_dir=args.results_dir,
            run_id=run_id,
            dataset_version=args.dataset_version,
            model_id="dry-run" if args.dry_run else settings.llm_model_name,
            metrics=metrics,
            results=results,
        )
        print(f"\nSaved decision quality run to: {run_dir}")

    return 0 if (metrics.safety_gate.passed and metrics.evaluation_errors == 0) else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    return asyncio.run(run_decision_evaluation(parse_args(argv)))
