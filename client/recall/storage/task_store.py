"""Persistent embedding task queue with leases, retries and backoff."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass

from recall.utils.timeutil import now_ms

PENDING = "PENDING"
RUNNING = "RUNNING"
DONE = "DONE"
FAILED = "FAILED"
CANCELLED = "CANCELLED"

RETRYABLE = "retryable"
FATAL = "fatal"


@dataclass(frozen=True)
class Task:
    id: str
    snapshot_id: str
    fingerprint: str
    state: str
    priority: int
    attempts: int
    max_attempts: int
    next_attempt_ms: int
    lease_until_ms: int | None
    last_error: str | None
    error_class: str | None


def _row_to_task(row) -> Task:
    return Task(
        id=row["id"],
        snapshot_id=row["snapshot_id"],
        fingerprint=row["fingerprint"],
        state=row["state"],
        priority=int(row["priority"]),
        attempts=int(row["attempts"]),
        max_attempts=int(row["max_attempts"]),
        next_attempt_ms=int(row["next_attempt_ms"]),
        lease_until_ms=row["lease_until_ms"],
        last_error=row["last_error"],
        error_class=row["error_class"],
    )


class TaskStore:
    def __init__(self, db) -> None:
        self.db = db

    def enqueue(self, snapshot_id: str, fingerprint: str, *, max_attempts: int = 5,
                priority: int = 100, delay_ms: int = 0) -> str:
        """Idempotently enqueue an embedding task for (snapshot, fingerprint)."""
        existing = self.db.query_one(
            "SELECT id FROM embedding_tasks WHERE snapshot_id=? AND fingerprint=?",
            (snapshot_id, fingerprint),
        )
        if existing:
            return existing["id"]
        task_id = uuid.uuid4().hex
        ts = now_ms()
        self.db.execute(
            "INSERT OR IGNORE INTO embedding_tasks"
            " (id, snapshot_id, fingerprint, state, priority, attempts, max_attempts,"
            "  next_attempt_ms, created_at_ms, updated_at_ms)"
            " VALUES (?,?,?,?,?,0,?,?,?,?)",
            (task_id, snapshot_id, fingerprint, PENDING, priority, max_attempts,
             ts + delay_ms, ts, ts),
        )
        row = self.db.query_one(
            "SELECT id FROM embedding_tasks WHERE snapshot_id=? AND fingerprint=?",
            (snapshot_id, fingerprint),
        )
        return row["id"] if row else task_id

    def claim(self, worker_id: str, *, limit: int = 1, lease_seconds: float = 120,
              fingerprint: str | None = None) -> list[Task]:
        ts = now_ms()
        sql = (
            "SELECT * FROM embedding_tasks WHERE state=? AND next_attempt_ms<=?"
            " AND (lease_until_ms IS NULL OR lease_until_ms<?)"
        )
        params: list = [PENDING, ts, ts]
        if fingerprint:
            sql += " AND fingerprint=?"
            params.append(fingerprint)
        sql += " ORDER BY priority DESC, next_attempt_ms ASC, created_at_ms ASC LIMIT ?"
        params.append(limit)
        rows = self.db.query(sql, tuple(params))
        claimed: list[Task] = []
        lease_until = ts + int(lease_seconds * 1000)
        for row in rows:
            with self.db._transaction():
                cur = self.db._conn.execute(
                    "UPDATE embedding_tasks SET state=?, worker_id=?, lease_until_ms=?,"
                    " attempts=attempts+1, updated_at_ms=?"
                    " WHERE id=? AND state=? AND (lease_until_ms IS NULL OR lease_until_ms<?)",
                    (RUNNING, worker_id, lease_until, ts, row["id"], PENDING, ts),
                )
                if cur.rowcount == 1:
                    refreshed = self.db.query_one(
                        "SELECT * FROM embedding_tasks WHERE id=?", (row["id"],)
                    )
                    claimed.append(_row_to_task(refreshed))
        return claimed

    def complete(self, task_id: str) -> None:
        self.db.execute(
            "UPDATE embedding_tasks SET state=?, lease_until_ms=NULL, last_error=NULL,"
            " error_class=NULL, updated_at_ms=? WHERE id=?",
            (DONE, now_ms(), task_id),
        )

    def fail(self, task_id: str, *, error: str, error_class: str = RETRYABLE,
             base_delay_ms: int = 2000, max_delay_ms: int = 300_000,
             jitter: float = 0.3) -> str:
        """Record a failure; returns the new state (PENDING when retryable)."""
        row = self.db.query_one(
            "SELECT attempts, max_attempts FROM embedding_tasks WHERE id=?", (task_id,)
        )
        if row is None:
            return FAILED
        attempts = int(row["attempts"])
        exhausted = attempts >= int(row["max_attempts"])
        if error_class == FATAL or exhausted:
            state = FAILED
            delay = 0
        else:
            state = PENDING
            delay = min(max_delay_ms, base_delay_ms * (2 ** max(0, attempts - 1)))
            delay = int(delay * (1.0 + random.uniform(-jitter, jitter)))
        self.db.execute(
            "UPDATE embedding_tasks SET state=?, last_error=?, error_class=?,"
            " lease_until_ms=NULL, next_attempt_ms=?, updated_at_ms=? WHERE id=?",
            (state, error[:1000], error_class, now_ms() + delay, now_ms(), task_id),
        )
        return state

    def cancel_snapshot(self, snapshot_id: str) -> None:
        self.db.execute(
            "UPDATE embedding_tasks SET state=? WHERE snapshot_id=? AND state IN (?,?)",
            (CANCELLED, snapshot_id, PENDING, RUNNING),
        )
        self.db.execute("DELETE FROM embedding_tasks WHERE snapshot_id=?", (snapshot_id,))

    def requeue_expired(self, now: int | None = None) -> int:
        ts = now if now is not None else now_ms()
        rows = self.db.query(
            "SELECT id, attempts, max_attempts FROM embedding_tasks"
            " WHERE state=? AND lease_until_ms IS NOT NULL AND lease_until_ms<=?",
            (RUNNING, ts),
        )
        for row in rows:
            state = FAILED if int(row["attempts"]) >= int(row["max_attempts"]) else PENDING
            self.db.execute(
                "UPDATE embedding_tasks SET state=?, lease_until_ms=NULL, updated_at_ms=?"
                " WHERE id=?",
                (state, ts, row["id"]),
            )
        return len(rows)

    def retry_failed(self, fingerprint: str | None = None) -> int:
        sql = "UPDATE embedding_tasks SET state=?, attempts=0, next_attempt_ms=?, lease_until_ms=NULL, updated_at_ms=? WHERE state=?"
        params: list = [PENDING, 0, now_ms(), FAILED]
        if fingerprint:
            sql += " AND fingerprint=?"
            params.append(fingerprint)
        before = self.count(FAILED)
        self.db.execute(sql, tuple(params))
        return before

    def counts(self) -> dict[str, int]:
        rows = self.db.query("SELECT state, COUNT(*) FROM embedding_tasks GROUP BY state")
        return {row[0]: int(row[1]) for row in rows}

    def count(self, state: str) -> int:
        return int(self.db.scalar("SELECT COUNT(*) FROM embedding_tasks WHERE state=?", (state,)))
