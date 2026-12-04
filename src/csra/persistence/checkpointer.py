"""SQLite-backed LangGraph BaseCheckpointSaver implementation."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from csra.persistence.database import DatabaseManager

logger = logging.getLogger(__name__)


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    """Durable SQLite checkpoint saver for LangGraph workflows."""

    def __init__(self, db: DatabaseManager) -> None:
        super().__init__()
        self.db = db

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch a checkpoint tuple by thread_id and optional checkpoint_id."""
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id")
        if not thread_id:
            return None
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = configurable.get("checkpoint_id")

        with self.db._lock:
            conn = self.db._conn
            if checkpoint_id:
                row = conn.execute(
                    "SELECT * FROM langgraph_checkpoints "
                    "WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM langgraph_checkpoints "
                    "WHERE thread_id = ? AND checkpoint_ns = ? "
                    "ORDER BY created_at DESC LIMIT 1",
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if row is None:
                return None

            try:
                checkpoint = self.serde.loads_typed((row["type"], row["checkpoint"]))
                metadata = self.serde.loads_typed((row["metadata_type"], row["metadata"]))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Corrupt checkpoint for thread_id=%s checkpoint_id=%s: %s",
                    thread_id,
                    row["checkpoint_id"],
                    exc,
                )
                return None

            writes_rows = conn.execute(
                "SELECT task_id, channel, type, value FROM langgraph_writes "
                "WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ? "
                "ORDER BY idx ASC",
                (thread_id, checkpoint_ns, row["checkpoint_id"]),
            ).fetchall()

            pending_writes = []
            for w in writes_rows:
                try:
                    val = self.serde.loads_typed((w["type"] or "json", w["value"]))
                    pending_writes.append((w["task_id"], w["channel"], val))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Corrupt pending write skipped: %s", exc)

            parent_config: RunnableConfig | None = None
            if row["parent_checkpoint_id"]:
                parent_config = {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": row["parent_checkpoint_id"],
                    }
                }

            return CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": row["checkpoint_id"],
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=parent_config,
                pending_writes=pending_writes,
            )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,  # noqa: ARG002
        before: RunnableConfig | None = None,  # noqa: ARG002
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints for a thread_id in reverse chronological order."""
        if not config:
            return
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id")
        if not thread_id:
            return
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        query = (
            "SELECT checkpoint_id FROM langgraph_checkpoints "
            "WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY created_at DESC"
        )
        params: list[Any] = [thread_id, checkpoint_ns]
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        with self.db._lock:
            rows = self.db._conn.execute(query, params).fetchall()
        for r in rows:
            tup = self.get_tuple(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": r["checkpoint_id"],
                    }
                }
            )
            if tup is not None:
                yield tup

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,  # noqa: ARG002
    ) -> RunnableConfig:
        """Persist a LangGraph checkpoint in SQLite."""
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        parent_id = configurable.get("checkpoint_id")

        ckpt_type, ckpt_bytes = self.serde.dumps_typed(checkpoint)
        meta_type, meta_bytes = self.serde.dumps_typed(metadata)
        now = datetime.now(UTC).isoformat()

        with self.db.transaction(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO langgraph_checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                "type, checkpoint, metadata_type, metadata, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_id,
                    ckpt_type,
                    ckpt_bytes,
                    meta_type,
                    meta_bytes,
                    now,
                ),
            )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",  # noqa: ARG002
    ) -> None:
        """Persist intermediate channel writes for a checkpoint."""
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = configurable["checkpoint_id"]

        with self.db.transaction(immediate=True) as conn:
            for idx, (channel, value) in enumerate(writes):
                val_type, val_bytes = self.serde.dumps_typed(value)
                conn.execute(
                    "INSERT OR REPLACE INTO langgraph_writes "
                    "(thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        idx,
                        channel,
                        val_type,
                        val_bytes,
                    ),
                )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path=task_path)
