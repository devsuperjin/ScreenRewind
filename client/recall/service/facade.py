"""Shared application facade: the single business-logic surface for CLI, UI and IPC."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from recall.capture.backend import CaptureBackend, CaptureBackendUnavailable, create_backend
from recall.capture.service import CaptureService
from recall.config import AppConfig, load_config
from recall.embedding.client import EmbeddingClient, EmbeddingError
from recall.embedding.worker import EmbeddingWorker
from recall.models.search import SearchFilters, SearchResult
from recall.models.snapshot import Snapshot
from recall.ocr.worker import OCRWorker
from recall.retrieval.engine import RetrievalEngine
from recall.storage.db import Database
from recall.storage.image_store import ImageStore
from recall.storage.metadata_store import MetadataStore
from recall.storage.task_store import TaskStore
from recall.storage.vector_store import VectorStore
from recall.utils.timeutil import day_bounds_ms, now_ms

logger = logging.getLogger(__name__)


class Recall:
    """Wires configuration, storage, capture, embedding and retrieval together."""

    def __init__(self, config: AppConfig | None = None, *, data_path: Path | None = None,
                 backend: CaptureBackend | None = None,
                 client: EmbeddingClient | None = None) -> None:
        self.config = config or load_config()
        self.data_path = Path(data_path) if data_path else self.config.data_path()
        self.data_path.mkdir(parents=True, exist_ok=True)
        try:
            self.data_path.chmod(0o700)
        except OSError:  # pragma: no cover
            pass
        self.db = Database(self.data_path / "metadata.db")
        self.metadata = MetadataStore(self.db)
        self.images = ImageStore(
            self.data_path,
            image_format=self.config.storage.image_format,
            quality=self.config.storage.image_quality,
            thumbnail_width=self.config.storage.thumbnail_width,
        )
        self.tasks = TaskStore(self.db)
        self.client = client or EmbeddingClient(self.config.embedding)
        self.retrieval = RetrievalEngine(self.client, self.metadata, self.vector_store,
                                         self.config)
        self.ocr_worker = OCRWorker(self.config.ocr) if self.config.ocr.enabled else None
        if backend is None and self.config.capture.enabled:
            try:
                kind = os.environ.get("RECALL_CAPTURE_BACKEND") or self.config.capture.backend
                backend = create_backend(kind,
                                         monitors=self.config.capture.monitors,
                                         image_scale=1.0)
            except Exception as exc:  # noqa: BLE001 - backend is optional
                logger.warning("no capture backend: %s", exc)
                backend = None
        self.backend = backend
        self.capture = CaptureService(
            self.config, backend, self.metadata, self.images, self.tasks,
            self.ocr_worker, task_key=self.task_key(),
        )
        if self.metadata.get_setting("capture_paused") == "1":
            self.capture.pause("restored")
            logger.info("capture restored in paused state (user preference)")
        self.embedding_worker = EmbeddingWorker(
            self.config, self.client, self.metadata, self.tasks,
            self.images, self.vector_store,
        )
        self._closed = False

    # -- wiring ----------------------------------------------------------
    def task_key(self) -> str:
        return f"{self.config.embedding.model}@{self.config.embedding.model_revision}"

    def vector_store(self, fingerprint, dimension: int) -> VectorStore:
        return VectorStore(self.data_path / "vectors", dimension,
                           fingerprint=fingerprint.digest)

    def current_vector_store(self) -> VectorStore | None:
        dimension = self.client.dimension
        if dimension is None:
            return None
        return self.vector_store(self.client.fingerprint(), dimension)

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.ocr_worker is not None:
                self.ocr_worker.close()
        finally:
            self.db.close()

    async def aclose(self) -> None:
        try:
            await self.client.close()
        finally:
            self.close()

    async def start_workers(self, stop_event: asyncio.Event) -> list[asyncio.Task]:
        tasks: list[asyncio.Task] = []
        if self.capture.consent_granted() and self.config.capture.enabled:
            tasks.append(asyncio.create_task(self.capture.run(), name="capture"))
        tasks.append(asyncio.create_task(self.embedding_worker.run(), name="embedding"))
        return tasks

    # -- search ----------------------------------------------------------
    async def search(self, query: str, top_k: int | None = None,
                     filters: SearchFilters | None = None) -> list[SearchResult]:
        return await self.retrieval.search(
            query, top_k=top_k or self.config.retrieval.top_k, filters=filters
        )

    # -- timeline --------------------------------------------------------
    def timeline(self, start_ms: int | None = None, end_ms: int | None = None,
                 application: str | None = None, limit: int = 200,
                 offset: int = 0) -> list[Snapshot]:
        if start_ms is None or end_ms is None:
            start_ms, end_ms = day_bounds_ms(datetime.now())
        return self.metadata.list_timeline(start_ms, end_ms, application, limit, offset)

    def applications(self) -> list[str]:
        return self.metadata.list_applications()

    def get_snapshot(self, snapshot_id: str) -> Snapshot | None:
        return self.metadata.get(snapshot_id)

    def image_file(self, snapshot: Snapshot) -> Path | None:
        return self.images.resolve(snapshot.image_path)

    def thumbnail_file(self, snapshot: Snapshot) -> Path | None:
        return self.images.resolve(snapshot.thumbnail_path)

    # -- deletion --------------------------------------------------------
    def delete_snapshot(self, snapshot_id: str) -> bool:
        snapshot = self.metadata.delete(snapshot_id)
        if snapshot is None:
            return False
        self._delete_vectors([snapshot_id])
        self.images.delete_snapshot_files(snapshot.image_path, snapshot.thumbnail_path)
        self.images.remove_empty_dirs()
        return True

    def delete_range(self, start_ms: int, end_ms: int) -> int:
        snapshots = self.metadata.delete_range(start_ms, end_ms)
        if not snapshots:
            return 0
        self._delete_vectors([s.id for s in snapshots])
        self.images.delete([p for s in snapshots for p in (s.image_path, s.thumbnail_path)])
        self.images.remove_empty_dirs()
        return len(snapshots)

    def _delete_vectors(self, snapshot_ids: list[str]) -> None:
        """Delete ids from *every* fingerprint table, not just the current model.

        Old-model tables must not resurrect a deleted snapshot after a model
        switch, and this also works while the embedding server is offline.
        """
        if not snapshot_ids:
            return
        import lancedb

        root = self.data_path / "vectors"
        if not root.exists():
            return
        quoted = ",".join("'" + sid.replace("'", "''") + "'" for sid in snapshot_ids)
        try:
            db = lancedb.connect(str(root))
            try:
                names = db.list_tables()
                names = getattr(names, "tables", names)
            except AttributeError:  # pragma: no cover - older lancedb
                names = db.table_names()
            names = names if isinstance(names, list) else list(names)
            for name in names:
                if not str(name).startswith("vectors_"):
                    continue
                table = db.open_table(name)
                table.delete(f"snapshot_id IN ({quoted})")
        except Exception as exc:  # pragma: no cover - defensive cleanup
            logger.warning("vector cleanup failed: %s", exc)

    # -- maintenance -----------------------------------------------------
    def storage_stats(self) -> dict:
        stats = self.metadata.stats()
        image_bytes = self.images.total_size_bytes()
        vector_bytes = 0
        vectors_dir = self.data_path / "vectors"
        if vectors_dir.exists():
            vector_bytes = sum(p.stat().st_size for p in vectors_dir.rglob("*") if p.is_file())
        db_bytes = (self.data_path / "metadata.db").stat().st_size if (
            self.data_path / "metadata.db").exists() else 0
        return {
            "snapshots": stats.snapshots,
            "indexed": stats.indexed,
            "pending_embedding": stats.pending_embedding,
            "failed": stats.failed,
            "applications": stats.applications,
            "image_bytes": image_bytes,
            "vector_bytes": vector_bytes,
            "metadata_bytes": db_bytes,
            "total_bytes": image_bytes + vector_bytes + db_bytes,
            "data_dir": str(self.data_path),
            "retention_days": self.config.storage.retention_days,
            "quota_gb": self.config.storage.quota_gb,
        }

    def cleanup(self, *, retention_days: int | None = None) -> dict:
        """Apply retention, quota and orphan-file cleanup. Returns a summary."""
        days = self.config.storage.retention_days if retention_days is None else retention_days
        removed_snapshots = 0
        removed_bytes = 0
        if days > 0:
            cutoff = now_ms() - days * 86_400_000
            old = self.metadata.purge_before(cutoff)
            for snapshot in old:
                for rel in (snapshot.image_path, snapshot.thumbnail_path):
                    path = self.images.resolve(rel)
                    if path and path.is_file():
                        removed_bytes += path.stat().st_size
            self.images.delete([p for s in old for p in (s.image_path, s.thumbnail_path)])
            self._delete_vectors([s.id for s in old])
            removed_snapshots += len(old)

        quota_bytes = int(self.config.storage.quota_gb * 1024 ** 3)
        live = self.metadata.list_timeline(0, now_ms() + 1, limit=1_000_000)
        total = self.images.total_size_bytes()
        for snapshot in reversed(live):  # oldest first
            if total <= quota_bytes:
                break
            path = self.images.resolve(snapshot.image_path)
            size = path.stat().st_size if path and path.is_file() else 0
            if self.delete_snapshot(snapshot.id):
                removed_snapshots += 1
                removed_bytes += size
                total -= size

        # Orphan image files (crash between file write and metadata insert).
        live = self.metadata.list_timeline(0, now_ms() + 1, limit=2_000_000)
        known = {p for s in live for p in (s.image_path, s.thumbnail_path) if p}
        orphans = self.images.orphan_files(known)
        orphan_bytes = sum(
            (self.images.resolve(rel).stat().st_size)
            for rel in orphans if self.images.resolve(rel)
        )
        self.images.delete(orphans)
        self.images.remove_empty_dirs()
        self.tasks.requeue_expired()

        return {
            "removed_snapshots": removed_snapshots,
            "removed_bytes": removed_bytes + orphan_bytes,
            "orphan_files": len(orphans),
            "remaining_bytes": self.images.total_size_bytes(),
            "retention_days": days,
        }

    def index_stats(self) -> dict:
        snapshots = self.metadata.stats()
        current = None
        if self.client.dimension is not None:
            current = self.vector_store(self.client.fingerprint(),
                                        self.client.dimension).stats()
        vectors_dir = self.data_path / "vectors"
        tables = []
        if vectors_dir.exists():
            tables = [p.name for p in vectors_dir.glob("vectors_*.lance")]
        return {
            "snapshots": snapshots.snapshots,
            "indexed": snapshots.indexed,
            "pending": snapshots.pending_embedding,
            "failed": snapshots.failed,
            "tasks": self.tasks.counts(),
            "current_index": asdict(current) if current else None,
            "index_tables": sorted(tables),
            "model": self.config.embedding.model,
            "model_revision": self.config.embedding.model_revision,
            "dimension": self.client.dimension,
        }

    async def rebuild_index(self) -> dict:
        """Re-embed every snapshot into a fresh index for the current model."""
        dimension = await self.client.probe_dimension()
        fingerprint = self.client.fingerprint()
        store = self.vector_store(fingerprint, dimension)
        store.drop()
        self.db.execute(
            "UPDATE snapshots SET embedding_status='PENDING', canonical_snapshot_id=NULL"
            " WHERE deleted=0"
        )
        self.db.execute("DELETE FROM embedding_tasks")
        count = 0
        for snapshot in self.metadata.list_timeline(
            0, now_ms() + 1, limit=1_000_000
        ):
            self.tasks.enqueue(snapshot.id, self.task_key())
            count += 1
        return {"requeued": count, "fingerprint": fingerprint.digest, "dimension": dimension}

    async def retry_failed_ocr(self, limit: int = 50) -> dict:
        """Re-run OCR for snapshots recorded as OCR_FAILED, then re-queue them."""
        if self.ocr_worker is None:
            return {"retried": 0, "succeeded": 0, "failed": 0,
                    "error": "OCR is disabled in configuration"}
        rows = self.db.query(
            "SELECT id, image_path FROM snapshots WHERE deleted=0 AND ocr_status='FAILED'"
            " ORDER BY timestamp_ms LIMIT ?",
            (limit,),
        )
        succeeded = failed = 0
        for row in rows:
            path = self.images.resolve(row["image_path"])
            if path is None or not path.exists():
                failed += 1
                continue
            try:
                from PIL import Image
                import numpy as np

                def load_rgb():
                    with Image.open(path) as image:
                        return np.asarray(image.convert("RGB"))

                array = await asyncio.to_thread(load_rgb)
                result = await self.ocr_worker.recognize_with_retry(array)
                self.metadata.update_ocr(
                    row["id"], list(result.blocks), result.text, "DONE",
                    duration_ms=result.duration_ms, model_version=result.model_version,
                )
                self.tasks.enqueue(row["id"], self.task_key(),
                                   max_attempts=self.config.embedding.max_retries)
                succeeded += 1
            except Exception as exc:  # noqa: BLE001 - reported in the result
                logger.warning("OCR retry failed for %s: %s", row["id"], exc)
                failed += 1
        return {"retried": len(rows), "succeeded": succeeded, "failed": failed}

    async def test_embedding(self) -> dict:
        healthy = await self.client.health_check()
        result = {"healthy": healthy, "base_url": self.config.embedding.base_url,
                  "model": self.config.embedding.model}
        if healthy:
            try:
                vector = await self.client.embed_text("Recall connection test")
                result["dimension"] = len(vector)
                result["fingerprint"] = self.client.fingerprint().digest
            except EmbeddingError as exc:
                result["error"] = str(exc)
        return result

    def grant_consent(self) -> None:
        self.capture.grant_consent()

    def revoke_consent(self) -> None:
        self.capture.revoke_consent()

    def consent_granted(self) -> bool:
        return self.capture.consent_granted()

    def status(self) -> dict:
        status = self.capture.status()
        status.update({
            "data_dir": str(self.data_path),
            "consent_granted": self.consent_granted(),
            "tasks": self.tasks.counts(),
            "pending_tasks": self.tasks.count("PENDING") + self.tasks.count("RUNNING"),
            "embedding": {
                "base_url": self.config.embedding.base_url,
                "model": self.config.embedding.model,
                "dimension": self.client.dimension,
                "worker_processed": self.embedding_worker.processed,
                "worker_failed": self.embedding_worker.failed,
                "last_error": self.embedding_worker.last_error,
            },
            "storage": self.storage_stats(),
            "pid": os.getpid(),
        })
        return status
