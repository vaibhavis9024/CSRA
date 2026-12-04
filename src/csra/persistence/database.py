"""SQLite database manager, schema migrations, and idempotent mock-store seeding."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from csra.tools.mock_data import DEFAULT_STORE_PATH

logger = logging.getLogger(__name__)

CURRENT_SCHEMA_VERSION = 2

MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL,
    account_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    order_status TEXT NOT NULL,
    order_date TEXT NOT NULL,
    items_json TEXT NOT NULL,
    total_amount REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);

CREATE TABLE IF NOT EXISTS payments (
    order_id TEXT PRIMARY KEY,
    payment_id TEXT NOT NULL,
    payment_status TEXT NOT NULL,
    amount REAL NOT NULL,
    transaction_ref TEXT
);

CREATE TABLE IF NOT EXISTS deliveries (
    order_id TEXT PRIMARY KEY,
    shipment_status TEXT NOT NULL,
    tracking_number TEXT,
    estimated_delivery TEXT,
    delivery_exception TEXT
);

CREATE TABLE IF NOT EXISTS refunds (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    amount REAL,
    status TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS replacements (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS action_ledger (
    action_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    trusted_customer_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    order_id TEXT NOT NULL,
    payment_id TEXT,
    transaction_ref TEXT,
    source_proposal_id TEXT NOT NULL,
    lifecycle_status TEXT NOT NULL,
    authorization_status TEXT,
    authorization_reason_codes_json TEXT NOT NULL DEFAULT '[]',
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    policy_refs_json TEXT NOT NULL DEFAULT '[]',
    requested_amount REAL,
    execution_attempts INTEGER NOT NULL DEFAULT 0,
    execution_result_json TEXT,
    verification_result_json TEXT,
    recovery_required INTEGER NOT NULL DEFAULT 0,
    failure_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_action_ledger_status ON action_ledger(lifecycle_status);
CREATE INDEX IF NOT EXISTS idx_action_ledger_session ON action_ledger(session_id);

CREATE TABLE IF NOT EXISTS pending_approvals (
    approval_id TEXT PRIMARY KEY,
    action_id TEXT NOT NULL UNIQUE,
    trusted_customer_id TEXT NOT NULL,
    approval_status TEXT NOT NULL,
    reason_codes_json TEXT NOT NULL DEFAULT '[]',
    approval_context_json TEXT NOT NULL DEFAULT '{}',
    approver_identity TEXT,
    decision_reason TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_approvals_status ON pending_approvals(approval_status);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    action_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    actor_identity TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT,
    reason_code TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_audit_events_action ON audit_events(action_id);

CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT NOT NULL,
    checkpoint BLOB NOT NULL,
    metadata_type TEXT NOT NULL DEFAULT 'msgpack',
    metadata BLOB NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE TABLE IF NOT EXISTS langgraph_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
"""


class DatabaseManager:
    """Thread-safe SQLite connection manager with versioned migrations and idempotent seeding."""

    def __init__(
        self,
        db_path: str | Path = "data/csra_state.db",
        seed_path: str | Path = DEFAULT_STORE_PATH,
    ) -> None:
        self.db_path = Path(db_path)
        self.seed_path = Path(seed_path)
        self._lock = threading.RLock()
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self.migrate()
        self.seed_if_empty()

    def _configure_connection(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")

    @contextmanager
    def transaction(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Execute a unit of work inside an explicit SQLite transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def migrate(self) -> int:
        """Apply repeatable schema migrations and return the active schema version."""
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);"
            )
            row = self._conn.execute(
                "SELECT MAX(version) AS max_ver FROM schema_migrations"
            ).fetchone()
            current_ver = int(row["max_ver"]) if row and row["max_ver"] is not None else 0

            if current_ver < 1:
                self._conn.executescript(MIGRATION_V1_SQL)
                now = datetime.now(UTC).isoformat()
                self._conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (1, now),
                )
                logger.info("Applied SQLite schema migration v1 at %s", self.db_path)
                current_ver = 1

            if current_ver < 2:
                cols = {
                    r["name"]
                    for r in self._conn.execute(
                        "PRAGMA table_info(langgraph_checkpoints)"
                    ).fetchall()
                }
                if "metadata_type" not in cols:
                    self._conn.execute(
                        "ALTER TABLE langgraph_checkpoints "
                        "ADD COLUMN metadata_type TEXT NOT NULL DEFAULT 'msgpack'"
                    )
                now = datetime.now(UTC).isoformat()
                self._conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (2, now),
                )
                logger.info("Applied SQLite schema migration v2 at %s", self.db_path)
                current_ver = 2
            return current_ver

    def seed_if_empty(self) -> bool:
        """Idempotently seed customers, orders, payments, and deliveries from JSON if empty."""
        if not self.seed_path.exists():
            return False
        with self.transaction(immediate=True) as conn:
            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM customers").fetchone()
            if count_row and int(count_row["cnt"]) > 0:
                return False

            data: dict[str, Any] = json.loads(self.seed_path.read_text(encoding="utf-8"))
            for c in data.get("customers", {}).values():
                conn.execute(
                    "INSERT OR IGNORE INTO customers (customer_id, name, tier, account_status) "
                    "VALUES (?, ?, ?, ?)",
                    (c["customer_id"], c["name"], c["tier"], c["account_status"]),
                )
            for o in data.get("orders", {}).values():
                conn.execute(
                    "INSERT OR IGNORE INTO orders "
                    "(order_id, customer_id, order_status, order_date, items_json, total_amount) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        o["order_id"],
                        o["customer_id"],
                        o["order_status"],
                        o["order_date"],
                        json.dumps(o.get("items", [])),
                        float(o["total_amount"]),
                    ),
                )
            for p in data.get("payments", {}).values():
                conn.execute(
                    "INSERT OR IGNORE INTO payments "
                    "(order_id, payment_id, payment_status, amount, transaction_ref) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        p["order_id"],
                        p["payment_id"],
                        p["payment_status"],
                        float(p["amount"]),
                        p.get("transaction_ref"),
                    ),
                )
            for d in data.get("deliveries", {}).values():
                conn.execute(
                    "INSERT OR IGNORE INTO deliveries "
                    "(order_id, shipment_status, tracking_number, estimated_delivery, "
                    "delivery_exception) VALUES (?, ?, ?, ?, ?)",
                    (
                        d["order_id"],
                        d["shipment_status"],
                        d.get("tracking_number"),
                        d.get("estimated_delivery"),
                        d.get("delivery_exception"),
                    ),
                )
            logger.info("Seeded SQLite store from %s", self.seed_path)
            return True

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
