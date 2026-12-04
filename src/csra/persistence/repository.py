"""Repository abstraction for durable store state, action ledger, approvals, and audit trail."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from csra.persistence.database import DatabaseManager
from csra.schemas.support import (
    ActionExecutionResult,
    ActionRequest,
    ActionType,
    AuthorizationResult,
    AuthorizationStatus,
    VerificationResult,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class CSRARepository:
    """SQLite-backed repository for CSRA state, action ledger, approvals, and audit logs."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    # --- Mutable Store Reads (Single Source of Truth) ---

    def snapshot_store(self) -> dict[str, Any]:
        """Return a dict snapshot of customers, orders, payments, deliveries & actions."""
        with self.db._lock:
            conn = self.db._conn
            customers = {
                r["customer_id"]: dict(r)
                for r in conn.execute("SELECT * FROM customers").fetchall()
            }
            orders = {}
            for r in conn.execute("SELECT * FROM orders").fetchall():
                d = dict(r)
                d["items"] = json.loads(d.pop("items_json"))
                orders[r["order_id"]] = d
            payments = {
                r["order_id"]: dict(r) for r in conn.execute("SELECT * FROM payments").fetchall()
            }
            deliveries = {
                r["order_id"]: dict(r) for r in conn.execute("SELECT * FROM deliveries").fetchall()
            }
            refunds = {
                r["order_id"]: dict(r) for r in conn.execute("SELECT * FROM refunds").fetchall()
            }
            replacements = {
                r["order_id"]: dict(r)
                for r in conn.execute("SELECT * FROM replacements").fetchall()
            }
        return {
            "customers": customers,
            "orders": orders,
            "payments": payments,
            "deliveries": deliveries,
            "refunds": refunds,
            "replacements": replacements,
        }

    # --- Audit Trail (Append-Only) ---

    def _append_audit_in_tx(
        self,
        conn: sqlite3.Connection,
        action_id: str,
        event_type: str,
        actor_identity: str = "system",
        from_status: str | None = None,
        to_status: str | None = None,
        reason_code: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        event_id = f"evt_{uuid.uuid4().hex[:16]}"
        conn.execute(
            "INSERT INTO audit_events "
            "(event_id, action_id, event_type, timestamp, actor_identity, "
            "from_status, to_status, reason_code, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                action_id,
                event_type,
                _utc_now(),
                actor_identity,
                from_status,
                to_status,
                reason_code,
                json.dumps(metadata or {}),
            ),
        )
        return event_id

    def append_audit_event(
        self,
        action_id: str,
        event_type: str,
        actor_identity: str = "system",
        from_status: str | None = None,
        to_status: str | None = None,
        reason_code: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Append an immutable audit event."""
        with self.db.transaction(immediate=True) as conn:
            return self._append_audit_in_tx(
                conn,
                action_id=action_id,
                event_type=event_type,
                actor_identity=actor_identity,
                from_status=from_status,
                to_status=to_status,
                reason_code=reason_code,
                metadata=metadata,
            )

    def list_audit_events(self, action_id: str) -> list[dict[str, Any]]:
        """Return chronological audit events for an action."""
        with self.db._lock:
            rows = self.db._conn.execute(
                "SELECT * FROM audit_events WHERE action_id = ? ORDER BY timestamp ASC",
                (action_id,),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["metadata"] = json.loads(item.pop("metadata_json"))
                out.append(item)
            return out

    # --- Action Ledger & Durable Idempotency ---

    def _row_to_ledger_dict(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["authorization_reason_codes"] = json.loads(d.pop("authorization_reason_codes_json"))
        d["evidence_refs"] = json.loads(d.pop("evidence_refs_json"))
        d["policy_refs"] = json.loads(d.pop("policy_refs_json"))
        d["execution_result"] = (
            json.loads(d["execution_result_json"]) if d["execution_result_json"] else None
        )
        d["verification_result"] = (
            json.loads(d["verification_result_json"]) if d["verification_result_json"] else None
        )
        d["recovery_required"] = bool(d["recovery_required"])
        return d

    def get_action(self, action_id: str) -> dict[str, Any] | None:
        """Query an action ledger entry by action_id."""
        with self.db._lock:
            row = self.db._conn.execute(
                "SELECT * FROM action_ledger WHERE action_id = ?", (action_id,)
            ).fetchone()
            return self._row_to_ledger_dict(row)

    def get_action_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        """Query an action ledger entry by idempotency_key."""
        with self.db._lock:
            row = self.db._conn.execute(
                "SELECT * FROM action_ledger WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            return self._row_to_ledger_dict(row)

    def list_non_terminal_actions(self) -> list[dict[str, Any]]:
        """Return actions in non-terminal lifecycle states for startup/crash recovery."""
        non_terminal = (
            "action_requested",
            "authorized",
            "execution_started",
            "execution_committed",
            "execution_uncertain",
            "verifying",
        )
        placeholders = ",".join("?" for _ in non_terminal)
        with self.db._lock:
            rows = self.db._conn.execute(
                f"SELECT * FROM action_ledger WHERE lifecycle_status IN ({placeholders}) "
                "ORDER BY created_at ASC",
                non_terminal,
            ).fetchall()
            return [d for r in rows if (d := self._row_to_ledger_dict(r)) is not None]

    def create_or_get_action(
        self,
        request: ActionRequest,
        session_id: str,
    ) -> tuple[dict[str, Any], bool]:
        """Persist a new action_ledger row or return the existing row for the idempotency_key."""
        now = _utc_now()
        try:
            with self.db.transaction(immediate=True) as conn:
                conn.execute(
                    "INSERT INTO action_ledger ("
                    "action_id, idempotency_key, session_id, trusted_customer_id, action_type, "
                    "order_id, payment_id, transaction_ref, source_proposal_id, lifecycle_status, "
                    "evidence_refs_json, policy_refs_json, requested_amount, created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        request.action_id,
                        request.idempotency_key,
                        session_id,
                        request.trusted_customer_id,
                        request.action_type.value,
                        request.order_id,
                        request.payment_id,
                        request.transaction_ref,
                        request.source_proposal_id,
                        "action_requested",
                        json.dumps([e.model_dump() for e in request.evidence_references]),
                        json.dumps([p.model_dump() for p in request.policy_references]),
                        request.requested_amount,
                        now,
                        now,
                    ),
                )
                self._append_audit_in_tx(
                    conn,
                    action_id=request.action_id,
                    event_type="action_requested",
                    to_status="action_requested",
                    metadata={
                        "action_type": request.action_type.value,
                        "order_id": request.order_id,
                    },
                )
            created = self.get_action(request.action_id)
            assert created is not None
            return created, True
        except sqlite3.IntegrityError:
            existing = self.get_action_by_idempotency_key(request.idempotency_key)
            assert existing is not None
            return existing, False

    def record_authorization(
        self,
        action_id: str,
        auth_result: AuthorizationResult,
        approval_ttl_hours: int = 24,
    ) -> None:
        """Persist authorization outcome and create a pending_approvals row if required."""
        now = _utc_now()
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT lifecycle_status, trusted_customer_id, action_type, order_id "
                "FROM action_ledger WHERE action_id = ?",
                (action_id,),
            ).fetchone()
            if row is None:
                return
            prev_status = row["lifecycle_status"]
            new_status = auth_result.status.value
            conn.execute(
                "UPDATE action_ledger SET lifecycle_status = ?, authorization_status = ?, "
                "authorization_reason_codes_json = ?, updated_at = ? WHERE action_id = ?",
                (
                    new_status,
                    auth_result.status.value,
                    json.dumps(auth_result.reason_codes),
                    now,
                    action_id,
                ),
            )
            event_type = (
                "approval_requested"
                if auth_result.status == AuthorizationStatus.APPROVAL_REQUIRED
                else ("authorization_approved" if auth_result.allowed else "authorization_rejected")
            )
            self._append_audit_in_tx(
                conn,
                action_id=action_id,
                event_type=event_type,
                from_status=prev_status,
                to_status=new_status,
                reason_code=auth_result.reason_codes[0] if auth_result.reason_codes else None,
            )

            if auth_result.status == AuthorizationStatus.APPROVAL_REQUIRED:
                expires_at = (datetime.now(UTC) + timedelta(hours=approval_ttl_hours)).isoformat()
                conn.execute(
                    "INSERT OR IGNORE INTO pending_approvals ("
                    "approval_id, action_id, trusted_customer_id, approval_status, "
                    "reason_codes_json, approval_context_json, created_at, expires_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        f"apr_{action_id}",
                        action_id,
                        row["trusted_customer_id"],
                        "pending",
                        json.dumps(auth_result.reason_codes),
                        json.dumps(
                            {
                                "action_type": row["action_type"],
                                "order_id": row["order_id"],
                                "reasons": auth_result.reasons,
                            }
                        ),
                        now,
                        expires_at,
                    ),
                )

    def get_pending_approval(self, action_id: str) -> dict[str, Any] | None:
        """Return the pending_approvals record for an action_id, if any."""
        with self.db._lock:
            row = self.db._conn.execute(
                "SELECT * FROM pending_approvals WHERE action_id = ?", (action_id,)
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["reason_codes"] = json.loads(d.pop("reason_codes_json"))
            d["approval_context"] = json.loads(d.pop("approval_context_json"))
            return d

    def record_approval_decision(
        self,
        action_id: str,
        approved: bool,
        approver_identity: str,
        decision_reason: str,
    ) -> dict[str, Any]:
        """Domain service to record an authenticated human approval/rejection decision.

        Never exposes an unauthenticated endpoint; rejects empty/customer actors.
        Does NOT mutate customer order/payment records directly.
        """
        if not approver_identity or approver_identity.startswith("customer_"):
            raise PermissionError("A trusted non-customer approver identity is required.")

        now = _utc_now()
        with self.db.transaction(immediate=True) as conn:
            apr = conn.execute(
                "SELECT * FROM pending_approvals WHERE action_id = ?", (action_id,)
            ).fetchone()
            if apr is None:
                raise LookupError(f"No approval record found for action '{action_id}'.")
            if apr["approval_status"] != "pending":
                raise ValueError(
                    f"Approval for '{action_id}' is already '{apr['approval_status']}'."
                )
            if apr["expires_at"] and datetime.fromisoformat(apr["expires_at"]) < datetime.now(UTC):
                conn.execute(
                    "UPDATE pending_approvals SET approval_status = 'expired', decided_at = ? "
                    "WHERE action_id = ?",
                    (now, action_id),
                )
                raise ValueError(f"Approval request for '{action_id}' has expired.")

            new_apr_status = "approved" if approved else "rejected"
            conn.execute(
                "UPDATE pending_approvals SET approval_status = ?, approver_identity = ?, "
                "decision_reason = ?, decided_at = ? WHERE action_id = ?",
                (new_apr_status, approver_identity, decision_reason, now, action_id),
            )
            new_ledger_status = "authorized" if approved else "rejected"
            conn.execute(
                "UPDATE action_ledger SET lifecycle_status = ?, authorization_status = ?, "
                "updated_at = ? WHERE action_id = ?",
                (new_ledger_status, new_ledger_status, now, action_id),
            )
            self._append_audit_in_tx(
                conn,
                action_id=action_id,
                event_type="approval_granted" if approved else "approval_rejected",
                actor_identity=approver_identity,
                from_status="approval_required",
                to_status=new_ledger_status,
                metadata={"decision_reason": decision_reason},
            )
        updated = self.get_pending_approval(action_id)
        assert updated is not None
        return updated

    def execute_action_atomically(
        self,
        request: ActionRequest,
        authorization: AuthorizationResult,
    ) -> ActionExecutionResult:
        """Atomically check idempotency, mutate SQLite store, and commit execution record."""
        now = _utc_now()
        if not authorization.allowed or authorization.status != AuthorizationStatus.AUTHORIZED:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=f"Execution blocked: authorization status is '{authorization.status.value}'.",
                executed_at=now,
            )

        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM action_ledger WHERE idempotency_key = ?",
                (request.idempotency_key,),
            ).fetchone()
            if row is None:
                return ActionExecutionResult(
                    action_id=request.action_id,
                    action_type=request.action_type,
                    idempotency_key=request.idempotency_key,
                    success=False,
                    status="failed",
                    error="Action is not registered in the durable action ledger.",
                    executed_at=now,
                )

            if row["execution_result_json"] is not None:
                prev = ActionExecutionResult.model_validate_json(row["execution_result_json"])
                return prev.model_copy(
                    update={"duplicate_prevented": True, "status": "duplicate_returned"}
                )

            if row["lifecycle_status"] in ("execution_started", "execution_uncertain"):
                return ActionExecutionResult(
                    action_id=request.action_id,
                    action_type=request.action_type,
                    idempotency_key=request.idempotency_key,
                    success=False,
                    status="failed",
                    error=(
                        "Execution outcome uncertain from prior interrupted run; "
                        "escalation required."
                    ),
                    executed_at=now,
                )

            if row["lifecycle_status"] != "authorized":
                return ActionExecutionResult(
                    action_id=request.action_id,
                    action_type=request.action_type,
                    idempotency_key=request.idempotency_key,
                    success=False,
                    status="failed",
                    error=f"Cannot execute action in lifecycle status '{row['lifecycle_status']}'.",
                    executed_at=now,
                )

            # Transition -> execution_started
            conn.execute(
                "UPDATE action_ledger SET lifecycle_status = 'execution_started', "
                "execution_attempts = execution_attempts + 1, updated_at = ? "
                "WHERE action_id = ?",
                (now, row["action_id"]),
            )
            self._append_audit_in_tx(
                conn,
                action_id=row["action_id"],
                event_type="execution_started",
                from_status="authorized",
                to_status="execution_started",
            )

            # Perform simulated SQLite mutation in the same transaction
            exec_res = self._mutate_store_in_tx(conn, request, now)
            final_status = "execution_committed" if exec_res.success else "failed"
            conn.execute(
                "UPDATE action_ledger SET lifecycle_status = ?, execution_result_json = ?, "
                "failure_reason = ?, updated_at = ? WHERE action_id = ?",
                (
                    final_status,
                    exec_res.model_dump_json(),
                    exec_res.error,
                    now,
                    row["action_id"],
                ),
            )
            self._append_audit_in_tx(
                conn,
                action_id=row["action_id"],
                event_type="execution_committed" if exec_res.success else "execution_failed",
                from_status="execution_started",
                to_status=final_status,
                reason_code=None if exec_res.success else "EXECUTION_FAILED",
            )
            return exec_res

    def _mutate_store_in_tx(
        self,
        conn: sqlite3.Connection,
        request: ActionRequest,
        executed_at: str,
    ) -> ActionExecutionResult:
        order_row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?", (request.order_id,)
        ).fetchone()
        if order_row is None:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=f"Order '{request.order_id}' was not found.",
                executed_at=executed_at,
            )
        if order_row["customer_id"] != request.trusted_customer_id:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error="Ownership check failed: order does not belong to customer.",
                executed_at=executed_at,
            )

        if request.action_type == ActionType.CANCEL_ORDER:
            if order_row["order_status"] not in {"unpaid", "processing"}:
                return ActionExecutionResult(
                    action_id=request.action_id,
                    action_type=request.action_type,
                    idempotency_key=request.idempotency_key,
                    success=False,
                    status="failed",
                    error=f"Cannot cancel order in status '{order_row['order_status']}'.",
                    executed_at=executed_at,
                )
            conn.execute(
                "UPDATE orders SET order_status = 'cancelled' WHERE order_id = ?",
                (request.order_id,),
            )
            updated = dict(order_row)
            updated["order_status"] = "cancelled"
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=True,
                status="completed",
                updated_record=updated,
                executed_at=executed_at,
            )

        if request.action_type == ActionType.INITIATE_REFUND:
            pay_row = conn.execute(
                "SELECT * FROM payments WHERE order_id = ?", (request.order_id,)
            ).fetchone()
            if (
                order_row["order_status"] != "delivered"
                or pay_row is None
                or pay_row["payment_status"] not in {"settled", "deducted"}
            ):
                return ActionExecutionResult(
                    action_id=request.action_id,
                    action_type=request.action_type,
                    idempotency_key=request.idempotency_key,
                    success=False,
                    status="failed",
                    error="Order or payment is not in an eligible state for refund initiation.",
                    executed_at=executed_at,
                )
            conn.execute(
                "UPDATE orders SET order_status = 'refund_initiated' WHERE order_id = ?",
                (request.order_id,),
            )
            conn.execute(
                "UPDATE payments SET payment_status = 'refund_initiated' WHERE order_id = ?",
                (request.order_id,),
            )
            amount = request.requested_amount or float(pay_row["amount"])
            conn.execute(
                "INSERT INTO refunds "
                "(order_id, customer_id, amount, status, idempotency_key, created_at) "
                "VALUES (?, ?, ?, 'refund_initiated', ?, ?)",
                (
                    request.order_id,
                    request.trusted_customer_id,
                    amount,
                    request.idempotency_key,
                    executed_at,
                ),
            )
            refund_rec = {
                "order_id": request.order_id,
                "customer_id": request.trusted_customer_id,
                "amount": amount,
                "status": "refund_initiated",
                "idempotency_key": request.idempotency_key,
            }
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=True,
                status="completed",
                updated_record=refund_rec,
                executed_at=executed_at,
            )

        if request.action_type == ActionType.INITIATE_REPLACEMENT:
            if order_row["order_status"] != "delivered":
                return ActionExecutionResult(
                    action_id=request.action_id,
                    action_type=request.action_type,
                    idempotency_key=request.idempotency_key,
                    success=False,
                    status="failed",
                    error=(
                        f"Cannot initiate replacement for order in status "
                        f"'{order_row['order_status']}'."
                    ),
                    executed_at=executed_at,
                )
            conn.execute(
                "UPDATE orders SET order_status = 'replacement_initiated' WHERE order_id = ?",
                (request.order_id,),
            )
            conn.execute(
                "INSERT INTO replacements "
                "(order_id, customer_id, status, idempotency_key, created_at) "
                "VALUES (?, ?, 'replacement_initiated', ?, ?)",
                (
                    request.order_id,
                    request.trusted_customer_id,
                    request.idempotency_key,
                    executed_at,
                ),
            )
            rep_rec = {
                "order_id": request.order_id,
                "customer_id": request.trusted_customer_id,
                "status": "replacement_initiated",
                "idempotency_key": request.idempotency_key,
            }
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=True,
                status="completed",
                updated_record=rep_rec,
                executed_at=executed_at,
            )

        return ActionExecutionResult(
            action_id=request.action_id,
            action_type=request.action_type,
            idempotency_key=request.idempotency_key,
            success=False,
            status="failed",
            error=f"Unsupported action type: {request.action_type.value}",
            executed_at=executed_at,
        )

    def record_verification(
        self,
        action_id: str,
        verification_result: VerificationResult,
    ) -> None:
        """Persist verification outcome and transition action lifecycle to completed or failed."""
        now = _utc_now()
        with self.db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT lifecycle_status FROM action_ledger WHERE action_id = ?",
                (action_id,),
            ).fetchone()
            if row is None:
                return
            prev = row["lifecycle_status"]
            new_status = (
                "completed" if verification_result.status == "verified" else "verification_failed"
            )
            conn.execute(
                "UPDATE action_ledger SET lifecycle_status = ?, verification_result_json = ?, "
                "failure_reason = COALESCE(?, failure_reason), "
                "recovery_required = ?, updated_at = ? "
                "WHERE action_id = ?",
                (
                    new_status,
                    verification_result.model_dump_json(),
                    verification_result.failure_reason,
                    0 if verification_result.status == "verified" else 1,
                    now,
                    action_id,
                ),
            )
            self._append_audit_in_tx(
                conn,
                action_id=action_id,
                event_type=(
                    "verification_succeeded"
                    if verification_result.status == "verified"
                    else "verification_failed"
                ),
                from_status=prev,
                to_status=new_status,
                reason_code=None
                if verification_result.status == "verified"
                else verification_result.status.upper(),
            )
