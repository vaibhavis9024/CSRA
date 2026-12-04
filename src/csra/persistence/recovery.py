"""Crash-safe startup and interrupted-action recovery service."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from csra.persistence.repository import CSRARepository
from csra.schemas.support import (
    ActionExecutionResult,
    ActionRequest,
    ActionType,
    ResolutionType,
)
from csra.tools.execution import verify_action_execution

logger = logging.getLogger(__name__)


class RecoveryReport(BaseModel):
    """Summary of actions inspected and recovered during startup/recovery."""

    inspected: int = 0
    resumed_verified: int = 0
    escalated_uncertain: int = 0
    marked_recovery_required: int = 0
    action_ids: list[str] = Field(default_factory=list)


class RecoveryService:
    """Recovers non-terminal actions in the durable ledger without duplicating mutations."""

    def __init__(self, repo: CSRARepository) -> None:
        self.repo = repo

    def recover_pending_actions(self) -> RecoveryReport:
        """Inspect non-terminal actions and recover or escalate safely."""
        pending = self.repo.list_non_terminal_actions()
        report = RecoveryReport(inspected=len(pending))
        if not pending:
            return report

        store_snapshot = self.repo.snapshot_store()
        now = datetime.now(UTC).isoformat()

        for row in pending:
            action_id = row["action_id"]
            status = row["lifecycle_status"]
            report.action_ids.append(action_id)

            # Case A: Interrupted mid-execution or uncertain outcome -> NEVER replay! Escalate.
            if status in ("execution_started", "execution_uncertain"):
                reason = (
                    f"Action interrupted in state '{status}'; outcome is uncertain. "
                    "Manual verification required before any retry."
                )
                with self.repo.db.transaction(immediate=True) as conn:
                    conn.execute(
                        "UPDATE action_ledger SET lifecycle_status = 'requires_investigation', "
                        "recovery_required = 1, failure_reason = ?, updated_at = ? "
                        "WHERE action_id = ?",
                        (reason, now, action_id),
                    )
                    self.repo._append_audit_in_tx(
                        conn,
                        action_id=action_id,
                        event_type="action_escalated",
                        from_status=status,
                        to_status="requires_investigation",
                        reason_code="INTERRUPTED_EXECUTION_UNCERTAIN",
                    )
                report.escalated_uncertain += 1
                logger.warning("Recovery escalated uncertain action=%s from=%s", action_id, status)
                continue

            # Case B: Execution committed (or verifying) -> resume verification only.
            if status in ("execution_committed", "verifying") and row.get("execution_result"):
                exec_res = ActionExecutionResult.model_validate(row["execution_result"])
                action_type = ActionType(row["action_type"])
                res_type_map = {
                    ActionType.INITIATE_REFUND: ResolutionType.REFUND_REVIEW,
                    ActionType.CANCEL_ORDER: ResolutionType.ORDER_CANCELLATION_REVIEW,
                    ActionType.INITIATE_REPLACEMENT: ResolutionType.REPLACEMENT_REVIEW,
                }
                req = ActionRequest(
                    action_id=action_id,
                    action_type=action_type,
                    trusted_customer_id=row["trusted_customer_id"],
                    order_id=row["order_id"],
                    payment_id=row.get("payment_id"),
                    transaction_ref=row.get("transaction_ref"),
                    source_proposal_id=row["source_proposal_id"],
                    source_resolution_type=res_type_map[action_type],
                    requested_amount=row.get("requested_amount"),
                    idempotency_key=row["idempotency_key"],
                )
                self.repo.append_audit_event(
                    action_id=action_id,
                    event_type="recovery_attempted",
                    from_status=status,
                    to_status="verifying",
                    reason_code="RESUME_VERIFICATION",
                )
                ver_res = verify_action_execution(req, exec_res, store_snapshot)
                self.repo.record_verification(action_id, ver_res)
                if ver_res.status == "verified":
                    report.resumed_verified += 1
                else:
                    report.escalated_uncertain += 1
                logger.info(
                    "Recovery verified committed action=%s result=%s",
                    action_id,
                    ver_res.status,
                )
                continue

            # Case C: Requested or authorized, never started execution -> mark recovery_required.
            with self.repo.db.transaction(immediate=True) as conn:
                conn.execute(
                    "UPDATE action_ledger SET recovery_required = 1, updated_at = ? "
                    "WHERE action_id = ?",
                    (now, action_id),
                )
                self.repo._append_audit_in_tx(
                    conn,
                    action_id=action_id,
                    event_type="recovery_attempted",
                    from_status=status,
                    to_status=status,
                    reason_code="INTERRUPTED_BEFORE_EXECUTION",
                )
            report.marked_recovery_required += 1
            logger.info("Marked pre-execution action=%s recovery_required=True", action_id)

        return report
