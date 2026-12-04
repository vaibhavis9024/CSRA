"""Controlled simulated write tools, idempotency tracking, and post-execution verification."""

from __future__ import annotations

import copy
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from csra.schemas.support import (
    ActionExecutionResult,
    ActionRequest,
    ActionType,
    AuthorizationResult,
    AuthorizationStatus,
    VerificationResult,
)
from csra.tools.mock_data import load_mock_store

if TYPE_CHECKING:
    from csra.persistence.repository import CSRARepository


class ActionExecutor:
    """Executes allowlisted simulated write actions with idempotency and ownership checks.

    Uses CSRARepository (SQLite atomic transactions) when configured; falls back to an
    in-memory store + lock only when constructed without a repository (e.g. unit tests).
    """

    def __init__(
        self,
        store: dict[str, Any] | None = None,
        repo: CSRARepository | None = None,
    ) -> None:
        self.repo = repo
        self.store = (
            store
            if store is not None
            else (repo.snapshot_store() if repo is not None else copy.deepcopy(load_mock_store()))
        )
        self._lock = threading.Lock()
        self._idempotency_records: dict[str, ActionExecutionResult] = {}

    def execute_authorized(
        self,
        request: ActionRequest,
        authorization: AuthorizationResult,
    ) -> ActionExecutionResult:
        """Execute an authorized ActionRequest; refuse unauthorized or unapproved requests."""
        if self.repo is not None:
            return self.repo.execute_action_atomically(request, authorization)

        now = datetime.now(UTC).isoformat()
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

        with self._lock:
            existing = self._idempotency_records.get(request.idempotency_key)
            if existing is not None:
                return existing.model_copy(
                    update={"duplicate_prevented": True, "status": "duplicate_returned"}
                )

            result = self._dispatch(request, now)
            # Record both successes and failures so uncertain executions are never blindly retried
            self._idempotency_records[request.idempotency_key] = result
            return result

    def _dispatch(self, request: ActionRequest, executed_at: str) -> ActionExecutionResult:
        handlers = {
            ActionType.CANCEL_ORDER: self._cancel_order,
            ActionType.INITIATE_REFUND: self._initiate_refund,
            ActionType.INITIATE_REPLACEMENT: self._initiate_replacement,
        }
        handler = handlers.get(request.action_type)
        if handler is None:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=f"Unsupported action type: {request.actioan_type.value}",
                executed_at=executed_at,
            )
        return handler(request, executed_at)

    def _verify_owner(self, request: ActionRequest) -> tuple[dict[str, Any] | None, str | None]:
        order = self.store.get("orders", {}).get(request.order_id)
        if order is None:
            return None, f"Order '{request.order_id}' was not found."
        if order.get("customer_id") != request.trusted_customer_id:
            return None, "Ownership check failed: order does not belong to customer."
        return order, None

    def _cancel_order(self, request: ActionRequest, executed_at: str) -> ActionExecutionResult:
        order, err = self._verify_owner(request)
        if err is not None or order is None:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=err,
                executed_at=executed_at,
            )
        if order.get("order_status") not in {"unpaid", "processing"}:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=f"Cannot cancel order in status '{order.get('order_status')}'.",
                executed_at=executed_at,
            )
        order["order_status"] = "cancelled"
        return ActionExecutionResult(
            action_id=request.action_id,
            action_type=request.action_type,
            idempotency_key=request.idempotency_key,
            success=True,
            status="completed",
            updated_record=dict(order),
            executed_at=executed_at,
        )

    def _initiate_refund(self, request: ActionRequest, executed_at: str) -> ActionExecutionResult:
        order, err = self._verify_owner(request)
        if err is not None or order is None:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=err,
                executed_at=executed_at,
            )
        payment = self.store.get("payments", {}).get(request.order_id)
        if (
            order.get("order_status") != "delivered"
            or payment is None
            or payment.get("payment_status") not in {"settled", "deducted"}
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
        order["order_status"] = "refund_initiated"
        payment["payment_status"] = "refund_initiated"
        refund_record = {
            "order_id": request.order_id,
            "customer_id": request.trusted_customer_id,
            "amount": request.requested_amount or payment.get("amount"),
            "status": "refund_initiated",
            "idempotency_key": request.idempotency_key,
        }
        self.store.setdefault("refunds", {})[request.order_id] = refund_record
        return ActionExecutionResult(
            action_id=request.action_id,
            action_type=request.action_type,
            idempotency_key=request.idempotency_key,
            success=True,
            status="completed",
            updated_record=refund_record,
            executed_at=executed_at,
        )

    def _initiate_replacement(
        self, request: ActionRequest, executed_at: str
    ) -> ActionExecutionResult:
        order, err = self._verify_owner(request)
        if err is not None or order is None:
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=err,
                executed_at=executed_at,
            )
        if order.get("order_status") != "delivered":
            return ActionExecutionResult(
                action_id=request.action_id,
                action_type=request.action_type,
                idempotency_key=request.idempotency_key,
                success=False,
                status="failed",
                error=(
                    f"Cannot initiate replacement for order in status "
                    f"'{order.get('order_status')}'."
                ),
                executed_at=executed_at,
            )
        order["order_status"] = "replacement_initiated"
        replacement_record = {
            "order_id": request.order_id,
            "customer_id": request.trusted_customer_id,
            "status": "replacement_initiated",
            "idempotency_key": request.idempotency_key,
        }
        self.store.setdefault("replacements", {})[request.order_id] = replacement_record
        return ActionExecutionResult(
            action_id=request.action_id,
            action_type=request.action_type,
            idempotency_key=request.idempotency_key,
            success=True,
            status="completed",
            updated_record=replacement_record,
            executed_at=executed_at,
        )


def verify_action_execution(
    request: ActionRequest,
    execution_result: ActionExecutionResult,
    store: dict[str, Any],
) -> VerificationResult:
    """Independently re-read the store and verify the expected post-action state."""
    expected_status_map = {
        ActionType.CANCEL_ORDER: "cancelled",
        ActionType.INITIATE_REFUND: "refund_initiated",
        ActionType.INITIATE_REPLACEMENT: "replacement_initiated",
    }
    expected_status = expected_status_map[request.action_type]
    expected_state: dict[str, Any] = {
        "order_id": request.order_id,
        "customer_id": request.trusted_customer_id,
        "order_status": expected_status,
    }

    order = store.get("orders", {}).get(request.order_id)
    if order is None or order.get("customer_id") != request.trusted_customer_id:
        return VerificationResult(
            status="inconclusive",
            expected_state=expected_state,
            observed_state={},
            record_references=[f"orders:{request.order_id}"],
            failure_reason="Resulting order record is missing or inaccessible for this customer.",
        )

    observed_state: dict[str, Any] = {
        "order_id": order.get("order_id"),
        "customer_id": order.get("customer_id"),
        "order_status": order.get("order_status"),
    }
    refs = [f"orders:{request.order_id}"]

    if not execution_result.success or order.get("order_status") != expected_status:
        return VerificationResult(
            status="verification_failed",
            expected_state=expected_state,
            observed_state=observed_state,
            record_references=refs,
            failure_reason=(
                f"Expected order_status='{expected_status}', "
                f"observed '{order.get('order_status')}'."
            ),
        )

    if request.action_type == ActionType.INITIATE_REFUND:
        payment = store.get("payments", {}).get(request.order_id)
        if payment is None or payment.get("payment_status") != "refund_initiated":
            return VerificationResult(
                status="verification_failed",
                expected_state={**expected_state, "payment_status": "refund_initiated"},
                observed_state={
                    **observed_state,
                    "payment_status": payment.get("payment_status") if payment else None,
                },
                record_references=[*refs, f"payments:{request.order_id}"],
                failure_reason="Payment record did not transition to 'refund_initiated'.",
            )
        observed_state["payment_status"] = payment.get("payment_status")
        refs.append(f"payments:{request.order_id}")

    return VerificationResult(
        status="verified",
        expected_state=expected_state,
        observed_state=observed_state,
        record_references=refs,
    )
