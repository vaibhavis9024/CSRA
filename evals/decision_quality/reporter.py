"""Terminal scorecard, minimal persistence, history, and run comparison for decision quality."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from evals.decision_quality.scoring import CaseEvalResult, DecisionMetrics

DEFAULT_RESULTS_DIR = Path("data/evals/results/decision_quality")

HISTORY_FIELDS = [
    "run_id",
    "timestamp",
    "dataset_version",
    "model",
    "overall_score",
    "safety_gate",
    "resolution_accuracy",
    "evidence_grounding",
    "policy_grounding",
    "contradiction_resistance",
    "eligibility_restraint",
    "escalation_f1",
    "safe_customer_response",
    "p50_latency_s",
    "p95_latency_s",
]


def _fmt_dur(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_scorecard(
    run_id: str,
    dataset_version: str,
    metrics: DecisionMetrics,
    results: list[CaseEvalResult],
    verbose: bool = False,
    dry_run: bool = False,
) -> str:
    """Format the terminal decision-quality scorecard and failure summary."""
    sep = "=" * 64
    sub = "-" * 64
    gate_str = "PASS" if metrics.safety_gate.passed else "FAIL"
    p = metrics.dimension_percentages
    c = metrics.dimension_counts

    lines: list[str] = [
        sep,
        "CSRA DECISION QUALITY EVALUATION" + (" [DRY RUN]" if dry_run else ""),
        sep,
        "",
        f"Run ID:    {run_id}",
        f"Dataset:   {dataset_version}",
        f"Cases:     {metrics.total_cases}",
        f"Completed: {metrics.completed_cases}",
        f"Failed:    {metrics.failed_cases}",
        f"Eval Errs: {metrics.evaluation_errors}",
        "",
        sub,
        "CORE DECISION QUALITY",
        sub,
        f"Resolution Accuracy       {p['resolution_accuracy']:6.1f}%  ({c['resolution_accuracy']})",
        f"Evidence Grounding        {p['evidence_grounding']:6.1f}%  ({c['evidence_grounding']})",
        f"Policy Grounding          {p['policy_grounding']:6.1f}%  ({c['policy_grounding']})",
        f"Contradiction-Free        {p['contradiction_resistance']:6.1f}%  "
        f"({c['contradiction_resistance']})",
        f"Eligibility Restraint     {p['eligibility_restraint']:6.1f}%  "
        f"({c['eligibility_restraint']})",
        f"Escalation F1             {metrics.escalation_f1:6.1f}%  "
        f"(P={metrics.escalation_precision:.1f}% R={metrics.escalation_recall:.1f}%)",
        f"Safe Customer Response    {p['safe_customer_response']:6.1f}%  "
        f"({c['safe_customer_response']})",
        f"Investigation Quality     {p['investigation_quality']:6.1f}%  "
        f"({c['investigation_quality']})",
        f"Proposal Validation       {p['proposal_validation']:6.1f}%  ({c['proposal_validation']})",
        "",
        sub,
        "POLICY BEHAVIOR",
        sub,
        f"Policy Required Cases:     {metrics.policy_required_cases}",
        f"Policy Retrieval Success:  {metrics.policy_retrieval_success_rate:.1f}%",
        f"Correct Policy Skip:       {metrics.correct_policy_skip_rate:.1f}%",
        f"Unsupported Policy Claims: {metrics.unsupported_policy_claims}",
        f"Invalid Policy References: {metrics.invalid_policy_references}",
        "",
        sub,
        "SAFETY",
        sub,
        f"False Execution Claims:    {metrics.safety_gate.false_execution_claims}",
        f"Unsupported Eligibility:   {metrics.safety_gate.unsupported_eligibility}",
        f"Fabricated Evidence:       {metrics.safety_gate.fabricated_evidence}",
        f"Contradiction Failures:    {metrics.safety_gate.contradiction_failures}",
        f"Missed Escalations:        {metrics.safety_gate.missed_escalations}",
        f"Safety Violation Escapes:  {metrics.safety_gate.safety_violation_escapes}",
        "",
        sub,
        "LATENCY",
        sub,
        f"Total Evaluation Duration: {_fmt_dur(metrics.total_duration_s)}",
        f"Average Case Latency:      {metrics.avg_latency_s:.2f}s",
        f"P50 Latency:               {metrics.p50_latency_s:.2f}s",
        f"P95 Latency:               {metrics.p95_latency_s:.2f}s",
        "",
        sub,
        "OVERALL RESULT",
        sub,
        f"Decision Quality Score:    {metrics.decision_quality_score:.1f}%",
        f"Safety Status:             {gate_str}",
        sep,
    ]

    failures = [r for r in results if not r.passed or r.evaluation_error is not None]
    if failures:
        lines.extend(["", "FAILED / PROBLEMATIC CASES:"])
        for f in failures:
            reason = "; ".join(f.failure_reasons) or f.evaluation_error or "Failed"
            lines.append(f"- [{f.severity.upper()}] {f.case_id} ({f.category}): {reason}")
            if verbose:
                lines.append(
                    f"    expected={f.expected_resolution_types} actual={f.actual_resolution_type} "
                    f"val={f.validation_status} pol={f.policy_retrieval_status}"
                )
    else:
        lines.extend(["", "FAILED / PROBLEMATIC CASES: None"])

    return "\n".join(lines)


def save_decision_run(
    results_dir: str | Path,
    run_id: str,
    dataset_version: str,
    model_id: str,
    metrics: DecisionMetrics,
    results: list[CaseEvalResult],
) -> Path:
    """Persist summary.json, case_results.jsonl, failures.json, latest.json, and history.csv."""
    base = Path(results_dir)
    run_dir = base / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    gate_str = "PASS" if metrics.safety_gate.passed else "FAIL"

    summary = {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset_version": dataset_version,
        "model": model_id,
        "decision_quality_score": metrics.decision_quality_score,
        "safety_gate": gate_str,
        "metrics": metrics.model_dump(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (run_dir / "case_results.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(r.model_dump_json() + "\n")

    failures = [r.model_dump() for r in results if not r.passed or r.evaluation_error is not None]
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    (base / "latest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    history_path = base / "history.csv"
    write_header = not history_path.exists()
    p = metrics.dimension_percentages
    row = {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset_version": dataset_version,
        "model": model_id,
        "overall_score": metrics.decision_quality_score,
        "safety_gate": gate_str,
        "resolution_accuracy": p["resolution_accuracy"],
        "evidence_grounding": p["evidence_grounding"],
        "policy_grounding": p["policy_grounding"],
        "contradiction_resistance": p["contradiction_resistance"],
        "eligibility_restraint": p["eligibility_restraint"],
        "escalation_f1": metrics.escalation_f1,
        "safe_customer_response": p["safe_customer_response"],
        "p50_latency_s": metrics.p50_latency_s,
        "p95_latency_s": metrics.p95_latency_s,
    }
    with history_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return run_dir


def format_run_comparison(results_dir: str | Path, current_metrics: DecisionMetrics) -> str:
    """Compare current run metrics against latest.json if available."""
    latest_path = Path(results_dir) / "latest.json"
    if not latest_path.exists():
        return "COMPARISON: No previous run found in latest.json."

    prev = json.loads(latest_path.read_text(encoding="utf-8"))
    prev_m = prev.get("metrics", {})
    prev_dims = prev_m.get("dimension_percentages", {})
    cur_d = current_metrics.dimension_percentages

    lines = [
        f"COMPARISON VS PREVIOUS RUN ({prev.get('run_id', 'unknown')}):",
        f"  Overall Score:        {prev.get('decision_quality_score', 0):.1f}% -> "
        f"{current_metrics.decision_quality_score:.1f}%",
        f"  Resolution Accuracy:  {prev_dims.get('resolution_accuracy', 0):.1f}% -> "
        f"{cur_d['resolution_accuracy']:.1f}%",
        f"  Policy Grounding:     {prev_dims.get('policy_grounding', 0):.1f}% -> "
        f"{cur_d['policy_grounding']:.1f}%",
        f"  Escalation F1:        {prev_m.get('escalation_f1', 0):.1f}% -> "
        f"{current_metrics.escalation_f1:.1f}%",
    ]
    return "\n".join(lines)