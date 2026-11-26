"""Snapshot metadata persistence (SQLite)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from recall.models.snapshot import OCRBlock, Snapshot
from recall.utils.timeutil import now_ms

_COLUMNS = (
    "id, timestamp_ms, screen_id, application, window_title, image_path, thumbnail_path, "
    "image_hash, perceptual_hash, ocr_text, ocr_blocks, ocr_status, embedding_status, "
    "embedding_fingerprint, canonical_snapshot_id, width, height, deleted"
)


def _row_to_snapshot(row) -> Snapshot:
    blocks: list[OCRBlock] = []
    try:
        blocks = [OCRBlock.from_dict(b) for b in json.loads(row["ocr_blocks"] or "[]")]
    except (ValueError, KeyError, TypeError):
        blocks = []
    return Snapshot(
        id=row["id"],
        timestamp_ms=int(row["timestamp_ms"]),
        screen_id=row["screen_id"],
        application=row["application"],
        window_title=row["window_title"],
        image_path=row["image_path"],
        thumbnail_path=row["thumbnail_path"],
        image_hash=row["image_hash"],
        perceptual_hash=row["perceptual_hash"] or "",
        ocr_text=row["ocr_text"] or "",
        ocr_blocks=blocks,
        ocr_status=row["ocr_status"],
        embedding_status=row["embedding_status"],
        embedding_fingerprint=row["embedding_fingerprint"],
        canonical_snapshot_id=row["canonical_snapshot_id"],
        width=int(row["width"]),
        height=int(row["height"]),
        deleted=bool(row["deleted"]),
    )


@dataclass(frozen=True)
class StorageStats:
    snapshots: int
    indexed: int
    pending_embedding: int
    failed: int
    applications: list[str]


class MetadataStore:
    def __init__(self, db) -> None:
        self.db = db

    # -- writes ----------------------------------------------------------
    def insert(self, snapshot: Snapshot) -> None:
        self.db.execute(
            "INSERT INTO snapshots ("
            " id, timestamp_ms, screen_id, application, window_title, image_path, thumbnail_path,"
            " image_hash, perceptual_hash, ocr_text, ocr_blocks, ocr_status, embedding_status,"
            " embedding_fingerprint, canonical_snapshot_id, width, height, deleted, created_at_ms"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                snapshot.id,
                snapshot.timestamp_ms,
                snapshot.screen_id,
                snapshot.application,
                snapshot.window_title,
                snapshot.image_path,
                snapshot.thumbnail_path,
                snapshot.image_hash,
                snapshot.perceptual_hash,
                snapshot.ocr_text,
                snapshot.ocr_blocks_json(),
                snapshot.ocr_status,
                snapshot.embedding_status,
                snapshot.embedding_fingerprint,
                snapshot.canonical_snapshot_id,
                snapshot.width,
                snapshot.height,
                1 if snapshot.deleted else 0,
                now_ms(),
            ),
        )

    def update_ocr(self, snapshot_id: str, blocks: list[OCRBlock], text: str,
                   status: str, error: str | None = None, duration_ms: float | None = None,
                   model_version: str | None = None) -> None:
        self.db.execute(
            "UPDATE snapshots SET ocr_text=?, ocr_blocks=?, ocr_status=?, ocr_error=?,"
            " ocr_duration_ms=?, ocr_model_version=? WHERE id=? AND deleted=0",
            (
                text,
                json.dumps([b.to_dict() for b in blocks], ensure_ascii=False),
                status,
                error,
                duration_ms,
                model_version,
                snapshot_id,
            ),
        )

    def set_ocr_status(self, snapshot_id: str, status: str, error: str | None = None) -> None:
        self.db.execute(
            "UPDATE snapshots SET ocr_status=?, ocr_error=? WHERE id=? AND deleted=0",
            (status, error, snapshot_id),
        )

    def set_embedding_status(self, snapshot_id: str, status: str,
                             fingerprint: str | None = None,
                             error: str | None = None) -> None:
        self.db.execute(
            "UPDATE snapshots SET embedding_status=?, embedding_fingerprint=COALESCE(?,"
            " embedding_fingerprint), embedding_error=? WHERE id=? AND deleted=0",
            (status, fingerprint, error, snapshot_id),
        )

    def mark_indexed(self, snapshot_id: str, fingerprint: str,
                     canonical_snapshot_id: str | None = None,
                     metrics: dict[str, int] | None = None) -> None:
        metrics = metrics or {}
        self.db.execute(
            "UPDATE snapshots SET embedding_status='DONE', embedding_fingerprint=?,"
            " embedding_error=NULL, canonical_snapshot_id=COALESCE(?, canonical_snapshot_id),"
            " embedding_width=COALESCE(?, embedding_width),"
            " embedding_height=COALESCE(?, embedding_height),"
            " embedding_payload_bytes=COALESCE(?, embedding_payload_bytes)"
            " WHERE id=? AND deleted=0",
            (fingerprint, canonical_snapshot_id, metrics.get("width"),
             metrics.get("height"), metrics.get("payload_bytes"), snapshot_id),
        )

    # -- reads -----------------------------------------------------------
    def get(self, snapshot_id: str, include_deleted: bool = False) -> Snapshot | None:
        sql = f"SELECT {_COLUMNS} FROM snapshots WHERE id=?"
        if not include_deleted:
            sql += " AND deleted=0"
        row = self.db.query_one(sql, (snapshot_id,))
        return _row_to_snapshot(row) if row else None

    def get_many(self, ids: list[str]) -> dict[str, Snapshot]:
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        rows = self.db.query(
            f"SELECT {_COLUMNS} FROM snapshots WHERE deleted=0 AND id IN ({placeholders})",
            tuple(ids),
        )
        return {row["id"]: _row_to_snapshot(row) for row in rows}

    def list_timeline(self, start_ms: int, end_ms: int, application: str | None = None,
                      limit: int = 200, offset: int = 0) -> list[Snapshot]:
        sql = f"SELECT {_COLUMNS} FROM snapshots WHERE deleted=0 AND timestamp_ms>=? AND timestamp_ms<?"
        params: list = [start_ms, end_ms]
        if application:
            sql += " AND application=?"
            params.append(application)
        sql += " ORDER BY timestamp_ms DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        return [_row_to_snapshot(row) for row in self.db.query(sql, tuple(params))]

    def list_applications(self, start_ms: int | None = None,
                          end_ms: int | None = None) -> list[str]:
        sql = "SELECT DISTINCT application FROM snapshots WHERE deleted=0 AND application IS NOT NULL"
        params: list = []
        if start_ms is not None:
            sql += " AND timestamp_ms>=?"
            params.append(start_ms)
        if end_ms is not None:
            sql += " AND timestamp_ms<?"
            params.append(end_ms)
        sql += " ORDER BY application"
        return [row[0] for row in self.db.query(sql, tuple(params))]

    def list_pending_embedding(self, limit: int = 50) -> list[Snapshot]:
        rows = self.db.query(
            f"SELECT {_COLUMNS} FROM snapshots WHERE deleted=0 AND embedding_status='PENDING'"
            " ORDER BY timestamp_ms LIMIT ?",
            (limit,),
        )
        return [_row_to_snapshot(row) for row in rows]

    def list_ocr_pending(self, limit: int = 50) -> list[Snapshot]:
        rows = self.db.query(
            f"SELECT {_COLUMNS} FROM snapshots WHERE deleted=0 AND ocr_status='PENDING'"
            " ORDER BY timestamp_ms LIMIT ?",
            (limit,),
        )
        return [_row_to_snapshot(row) for row in rows]

    # -- deletes ---------------------------------------------------------
    def _delete_rows(self, where: str, params: tuple) -> list[Snapshot]:
        rows = self.db.query(f"SELECT {_COLUMNS} FROM snapshots WHERE deleted=0 AND {where}", params)
        snapshots = [_row_to_snapshot(row) for row in rows]
        if not snapshots:
            return []
        ids = [s.id for s in snapshots]
        placeholders = ",".join("?" * len(ids))
        self.db.execute(
            f"UPDATE snapshots SET deleted=1, ocr_text='', ocr_blocks='[]'"
            f" WHERE id IN ({placeholders})",
            tuple(ids),
        )
        self.db.execute(
            f"DELETE FROM embedding_tasks WHERE snapshot_id IN ({placeholders})", tuple(ids)
        )
        return snapshots

    def delete(self, snapshot_id: str) -> Snapshot | None:
        deleted = self._delete_rows("id=?", (snapshot_id,))
        return deleted[0] if deleted else None

    def delete_range(self, start_ms: int, end_ms: int) -> list[Snapshot]:
        return self._delete_rows("timestamp_ms>=? AND timestamp_ms<?", (start_ms, end_ms))

    def purge_before(self, timestamp_ms: int) -> list[Snapshot]:
        return self._delete_rows("timestamp_ms<?", (timestamp_ms,))

    def hard_delete(self, snapshot_id: str) -> None:
        self.db.execute("DELETE FROM embedding_tasks WHERE snapshot_id=?", (snapshot_id,))
        self.db.execute("DELETE FROM snapshots WHERE id=?", (snapshot_id,))

    # -- settings --------------------------------------------------------
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.db.query_one("SELECT value FROM settings WHERE key=?", (key,))
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO settings(key, value, updated_at_ms) VALUES (?,?,?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at_ms=excluded.updated_at_ms",
            (key, value, now_ms()),
        )

    # -- stats -----------------------------------------------------------
    def stats(self) -> StorageStats:
        snapshots = int(self.db.scalar("SELECT COUNT(*) FROM snapshots WHERE deleted=0"))
        indexed = int(self.db.scalar(
            "SELECT COUNT(*) FROM snapshots WHERE deleted=0 AND embedding_status='DONE'"))
        pending = int(self.db.scalar(
            "SELECT COUNT(*) FROM snapshots WHERE deleted=0 AND embedding_status IN ('PENDING','RUNNING')"))
        failed = int(self.db.scalar(
            "SELECT COUNT(*) FROM snapshots WHERE deleted=0 AND"
            " (embedding_status='FAILED' OR ocr_status='FAILED')"))
        return StorageStats(snapshots, indexed, pending, failed, self.list_applications())


def image_paths(snapshot: Snapshot, data_dir: Path) -> list[Path]:
    paths = []
    for rel in (snapshot.image_path, snapshot.thumbnail_path):
        if rel:
            paths.append(data_dir / rel)
    return paths
