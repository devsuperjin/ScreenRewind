"""Background embedding worker: persistent queue -> model -> LanceDB."""

from __future__ import annotations

import asyncio
import logging
import socket

from recall.config import AppConfig
from recall.embedding.preprocessing import prepare_image
from recall.embedding.client import (
    EmbeddingClient,
    EmbeddingDimensionMismatch,
    EmbeddingError,
    EmbeddingRequestRejected,
    EmbeddingUnavailable,
)
from recall.models.snapshot import Snapshot
from recall.storage.metadata_store import MetadataStore
from recall.storage.task_store import FATAL, RETRYABLE, Task, TaskStore
from recall.storage.vector_store import VectorStore
from recall.utils.timeutil import now_ms

logger = logging.getLogger(__name__)

WORKER_LEASE_SECONDS = 120.0


class EmbeddingWorker:
    """Consumes the persistent task queue with bounded concurrency."""

    def __init__(self, config: AppConfig, client: EmbeddingClient, metadata: MetadataStore,
                 tasks: TaskStore, image_store, vector_store_factory,
                 *, worker_id: str | None = None) -> None:
        self.config = config
        self.client = client
        self.metadata = metadata
        self.tasks = tasks
        self.image_store = image_store
        self.vector_store_factory = vector_store_factory
        self.worker_id = worker_id or f"{socket.gethostname()}:{id(self):x}"
        self._stop = asyncio.Event()
        self._vector_store: VectorStore | None = None
        self.processed = 0
        self.failed = 0
        self.last_error: str | None = None
        self.last_metrics: dict[str, int] | None = None

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    async def _store(self) -> VectorStore:
        if self._vector_store is None:
            dimension = await self.client.probe_dimension()
            fingerprint = self.client.fingerprint()
            self._vector_store = self.vector_store_factory(fingerprint, dimension)
        return self._vector_store

    async def run(self) -> None:
        """Run ``concurrency`` consumers until stopped."""
        fingerprint = None
        try:
            fingerprint = (await self._store()).fingerprint
            logger.info("embedding worker ready (fingerprint=%s)", fingerprint)
        except EmbeddingError as exc:
            logger.warning("embedding server not ready, worker will retry: %s", exc)
        consumers = [
            asyncio.create_task(self._consume(fingerprint), name=f"embedding-worker-{i}")
            for i in range(self.config.embedding.concurrency)
        ]
        try:
            await self._stop.wait()
        finally:
            for task in consumers:
                task.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)

    async def _consume(self, fingerprint: str | None) -> None:
        while not self._stop.is_set():
            try:
                await self._store()
                dimension = self.client.dimension
                fp = self.client.fingerprint()
                claimed = self.tasks.claim(
                    self.worker_id, limit=1, lease_seconds=WORKER_LEASE_SECONDS
                )
                if not claimed:
                    await self._idle()
                    continue
                for task in claimed:
                    await self._process(task)
            except asyncio.CancelledError:
                raise
            except EmbeddingUnavailable as exc:
                logger.debug("embedding unavailable: %s", exc)
                await self._idle(delay=5.0)
            except Exception:  # pragma: no cover - defensive loop guard
                logger.exception("embedding worker loop error")
                await self._idle(delay=2.0)

    async def _idle(self, delay: float = 1.0) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass

    async def _process(self, task: Task) -> None:
        snapshot = self.metadata.get(task.snapshot_id)
        if snapshot is None:
            self.tasks.cancel_snapshot(task.snapshot_id)
            return
        try:
            vector = await self._embed(snapshot)
            if self._is_semantic_duplicate(snapshot, vector):
                self.tasks.complete(task.id)
                self.metadata.set_embedding_status(
                    snapshot.id, "DONE", self.client.fingerprint().digest
                )
                self.processed += 1
                return
            store = await self._store()
            store.upsert([{
                "snapshot_id": snapshot.id,
                "timestamp_ms": snapshot.timestamp_ms,
                "application": snapshot.application or "",
                "screen_id": snapshot.screen_id,
                "embedding_fingerprint": store.fingerprint,
                "vector": vector,
            }])
            self.metadata.mark_indexed(
                snapshot.id, self.client.fingerprint().digest,
                metrics=self.last_metrics,
            )
            self.tasks.complete(task.id)
            self.processed += 1
            logger.debug("indexed snapshot %s", snapshot.id)
        except EmbeddingUnavailable as exc:
            self.tasks.fail(task.id, error=str(exc), error_class=RETRYABLE)
            self.failed += 1
            self.last_error = f"offline: {exc}"
            logger.debug("embedding offline for %s: %s", snapshot.id, exc)
        except (EmbeddingRequestRejected, EmbeddingDimensionMismatch) as exc:
            self.tasks.fail(task.id, error=str(exc), error_class=FATAL)
            self.metadata.set_embedding_status(snapshot.id, "FAILED", error=str(exc))
            self.failed += 1
            self.last_error = str(exc)
            logger.error("embedding rejected for %s: %s", snapshot.id, exc)
        except Exception as exc:  # noqa: BLE001 - vector store / IO failure
            logger.exception("embedding task failed for %s", snapshot.id)
            self.tasks.fail(task.id, error=f"{type(exc).__name__}: {exc}", error_class=RETRYABLE)
            self.metadata.set_embedding_status(snapshot.id, "PENDING",
                                               error=f"{type(exc).__name__}: {exc}")
            self.failed += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    async def _embed(self, snapshot: Snapshot) -> list[float]:
        path = self.image_store.resolve(snapshot.image_path)
        if path is None or not path.exists():
            raise EmbeddingRequestRejected(f"image missing for snapshot {snapshot.id}")
        image_bytes = await asyncio.to_thread(path.read_bytes)
        prepared = await asyncio.to_thread(
            prepare_image, image_bytes, self.config.embedding.max_image_pixels
        )
        self.last_metrics = {
            "width": prepared.width,
            "height": prepared.height,
            "payload_bytes": prepared.payload_bytes,
        }
        return await self.client.embed_prepared(prepared, snapshot.ocr_text)

    def _is_semantic_duplicate(self, snapshot: Snapshot, vector: list[float]) -> bool:
        dedup = self.config.deduplication
        if not dedup.semantic_enabled or self._vector_store is None:
            return False
        from recall.capture.dedup import important_text_changed
        from recall.models.search import SearchFilters
        from recall.storage.image_store import hamming_distance

        window_ms = int(dedup.time_window_seconds * 1000)
        hits = self._vector_store.search(
            vector, top_k=1,
            filters=SearchFilters(
                start_timestamp_ms=snapshot.timestamp_ms - window_ms,
                end_timestamp_ms=snapshot.timestamp_ms + 1,
                application=snapshot.application,
                screen_id=snapshot.screen_id,
            ),
        )
        if not hits:
            return False
        nearest = hits[0]
        previous = self.metadata.get(nearest.snapshot_id)
        if previous is None or previous.screen_id != snapshot.screen_id:
            return False
        if nearest.similarity < dedup.semantic_threshold:
            return False
        if (previous.perceptual_hash and snapshot.perceptual_hash
                and hamming_distance(previous.perceptual_hash, snapshot.perceptual_hash)
                > dedup.phash_threshold):
            return False
        if important_text_changed(previous.ocr_text, snapshot.ocr_text):
            return False
        self.metadata.db.execute(
            "UPDATE snapshots SET canonical_snapshot_id=? WHERE id=?",
            (nearest.snapshot_id, snapshot.id),
        )
        logger.info("semantic duplicate of %s skipped", nearest.snapshot_id)
        return True


def pending_summary(tasks: TaskStore) -> dict[str, int]:
    return tasks.counts()
