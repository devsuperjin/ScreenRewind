"""SQLite access layer: WAL mode, transactions, schema migrations, no FTS tables."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).with_name("migrations")


class Database:
    """Thread-safe SQLite wrapper.

    A single connection is used, guarded by a re-entrant lock. All access is
    short-lived and local, which keeps the daemon and UI simple and safe.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._migrate()

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- migration -------------------------------------------------------
    def _migrate(self) -> None:
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version INTEGER PRIMARY KEY, applied_at_ms INTEGER NOT NULL)"
            )
            applied = {
                row[0] for row in self._conn.execute("SELECT version FROM schema_migrations")
            }
            for script in sorted(MIGRATIONS_DIR.glob("*.sql")):
                version = int(script.name.split("_", 1)[0])
                if version in applied:
                    continue
                sql = script.read_text(encoding="utf-8")
                # executescript() commits implicitly, so the whole migration
                # (schema + version row) is wrapped in one explicit transaction.
                self._conn.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + sql
                    + "\nINSERT INTO schema_migrations(version, applied_at_ms) VALUES "
                    f"({version}, {_now_ms()});\nCOMMIT;"
                )

    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        return int(row[0] or 0)

    # -- query helpers ---------------------------------------------------
    def _transaction(self):
        return _Transaction(self._conn)

    def execute(self, sql: str, params: tuple | list = ()) -> None:
        with self._lock, self._transaction():
            self._conn.execute(sql, params)

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        with self._lock, self._transaction():
            self._conn.executemany(sql, rows)

    def query(self, sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: tuple | list = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def scalar(self, sql: str, params: tuple | list = (), default=0):
        row = self.query_one(sql, params)
        if row is None or row[0] is None:
            return default
        return row[0]


class _Transaction:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def __enter__(self):
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.conn.execute("COMMIT")
        else:
            self.conn.execute("ROLLBACK")


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)
