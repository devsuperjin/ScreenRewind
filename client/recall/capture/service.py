"""Capture service: scheduler -> privacy/dedup -> snapshot -> OCR -> queue."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from recall.capture.backend import CaptureBackend, CaptureBackendUnavailable
from recall.capture.dedup import ChangeDetector
from recall.capture.privacy import PrivacyFilter, redact_image, screen_locked
from recall.capture.scheduler import BoundedFrameQueue, CaptureScheduler
from recall.config import AppConfig
from recall.models.snapshot import ScreenFrame, Snapshot
from recall.ocr.worker import OCRWorker
from recall.storage.image_store import ImageStore, exact_hash, perceptual_hash
from recall.storage.metadata_store import MetadataStore
from recall.storage.task_store import TaskStore
from recall.utils.timeutil import now_ms

logger = logging.getLogger(__name__)

CONSENT_KEY = "consent_granted"
PAUSED_KEY = "capture_paused"
LAST_CAPTURE_KEY = "last_capture_ms"


@dataclass
class CaptureStats:
    frames_captured: int = 0
    snapshots_created: int = 0
    skipped_excluded: int = 0
    skipped_duplicate: int = 0
    skipped_sensitive: int = 0
    redacted: int = 0
    ocr_failures: int = 0
    capture_errors: int = 0
    dropped_frames: int = 0
    last_error: str | None = None
    last_capture_ms: int | None = None
    backend: str = "none"
    recoveries: int = 0
    monitors: list[dict] = field(default_factory=list)


class CaptureService:
    """Owns screen capture, dedup, local OCR and task enqueueing.

    Independent of the UI; runs inside the daemon and is fully mock-testable.
    """

    def __init__(self, config: AppConfig, backend: CaptureBackend | None,
                 metadata: MetadataStore, images: ImageStore, tasks: TaskStore,
                 ocr_worker: OCRWorker | None, *, task_key: str,
                 on_pause_changed: Callable[[bool], None] | None = None) -> None:
        self.config = config
        self.backend = backend
        self.metadata = metadata
        self.images = images
        self.tasks = tasks
        self.ocr_worker = ocr_worker
        self.task_key = task_key
        self.privacy = PrivacyFilter(config.privacy)
        self.detector = ChangeDetector(
            config.deduplication, config.capture.keyframe_interval_seconds
        )
        self.queue: BoundedFrameQueue = BoundedFrameQueue(config.capture.max_queue_size)
        self.scheduler = CaptureScheduler(config.capture.interval_seconds)
        self.stats = CaptureStats()
        self.paused = False
        self._pause_reason: str | None = None
        self._stop = asyncio.Event()
        self._on_pause_changed = on_pause_changed
        self._ocr_available = bool(config.ocr.enabled and ocr_worker is not None)
        self._last_wall = time.time()
        self._last_mono = time.monotonic()
        self._empty_captures = 0
        self._last_recovery = 0.0
        self._last_frame_mono = 0.0
        self._initializing = False
        self._resume_pending = False

    # -- lifecycle -------------------------------------------------------
    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    @property
    def paused_reason(self) -> str | None:
        return self._pause_reason

    def stop(self) -> None:
        self._stop.set()

    def pause(self, reason: str = "user") -> None:
        # Persist the user's choice: a daemon restart (or reboot) must not
        # silently start recording again.
        self.metadata.set_setting(PAUSED_KEY, "1")
        if not self.paused:
            self.paused = True
            self._pause_reason = reason
            logger.info("capture paused (%s)", reason)
            if self._on_pause_changed:
                self._on_pause_changed(True)

    def resume(self) -> None:
        self.metadata.set_setting(PAUSED_KEY, "0")
        if self.paused:
            self.paused = False
            self._pause_reason = None
            # Keep the very next frame so the user immediately sees that
            # recording resumed, even if the screen has not changed.
            self.detector.force_keep_next()
            self._resume_pending = True
            self._last_wall = time.time()
            self._last_mono = time.monotonic()
            logger.info("capture resumed")
            if self._on_pause_changed:
                self._on_pause_changed(False)

    def consent_granted(self) -> bool:
        return self.metadata.get_setting(CONSENT_KEY, "0") == "1" or not self.config.privacy.require_consent

    def grant_consent(self) -> None:
        self.metadata.set_setting(CONSENT_KEY, "1")

    def revoke_consent(self) -> None:
        self.metadata.set_setting(CONSENT_KEY, "0")
        self.pause("consent-revoked")

    # -- main loop -------------------------------------------------------
    async def run(self) -> None:
        if self.backend is None:
            self.stats.last_error = "no capture backend"
            logger.error("capture service has no backend")
            return
        try:
            await asyncio.to_thread(self.backend.initialize)
        except (CaptureBackendUnavailable, Exception) as exc:  # noqa: BLE001
            self.stats.last_error = str(exc)
            logger.error("capture backend unavailable: %s", exc)
            return
        self.stats.backend = getattr(self.backend, "name", "unknown")
        consumers = [
            asyncio.create_task(self._consume_frames(), name="recall-frame-worker")
            for _ in range(max(1, self.config.ocr.workers))
        ]
        try:
            async for _ in self.scheduler.ticks(self._stop):
                await self._tick()
        finally:
            self._stop.set()
            for task in consumers:
                task.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)
            await asyncio.to_thread(self.backend.close)
            if self.ocr_worker is not None:
                self.ocr_worker.close()

    async def _tick(self) -> None:
        if self.paused or not self.running:
            return
        await self._check_wake_from_sleep()
        await self._check_stale_stream()
        if self.config.privacy.pause_on_screen_lock and await asyncio.to_thread(screen_locked):
            self._pause_reason = "screen-locked"
            return
        self._pause_reason = None
        try:
            frames = await asyncio.to_thread(self.backend.capture)
        except Exception as exc:  # noqa: BLE001 - keep the service alive
            self.stats.capture_errors += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("capture failed")
            return
        if not frames:
            self._empty_captures += 1
            self.stats.last_error = "capture returned no frames"
            # A dead PipeWire session after suspend never errors, it just returns
            # nothing; try to re-establish it, at most once a minute.
            if self._empty_captures >= 3:
                await self._recover_backend("no frames")
            return
        self._empty_captures = 0
        self._last_frame_mono = time.monotonic()
        self.stats.frames_captured += len(frames)
        for frame in frames:
            await self.queue.put(frame)
        self.stats.dropped_frames = self.queue.dropped
        self.stats.last_capture_ms = frames[0].timestamp_ms
        self.metadata.set_setting(LAST_CAPTURE_KEY, str(frames[0].timestamp_ms))

    async def _check_wake_from_sleep(self) -> None:
        """Detect a suspend/resume gap and rebuild the capture session."""
        wall, mono = time.time(), time.monotonic()
        gap = (wall - self._last_wall) - (mono - self._last_mono)
        self._last_wall, self._last_mono = wall, mono
        if gap > 30.0:
            logger.info("system resumed after ~%.0fs sleep; reinitializing capture", gap)
            await self._recover_backend("resumed from sleep", force=True)

    def _sample_age(self) -> float | None:
        probe = getattr(self.backend, "sample_age_seconds", None)
        return probe() if callable(probe) else None

    async def _check_stale_stream(self) -> None:
        """A suspended/locked GNOME session can silently stop the PipeWire stream.

        Frames keep being returned from the cache, so change detection sees an
        unchanged screen forever. Detect it via the sample age and rebuild the
        portal session (restore token makes this prompt-free on GNOME).
        """
        age = self._sample_age()
        if age is None:
            return
        interval = self.config.capture.interval_seconds
        threshold = 20.0 if self._resume_pending else 120.0
        if age > threshold:
            reason = "stale stream after resume" if self._resume_pending else "stale stream"
            logger.warning("newest frame is %.0fs old (%s); reinitializing capture",
                           age, reason)
            await self._recover_backend(reason, force=True)
        self._resume_pending = False

    async def _recover_backend(self, reason: str, *, force: bool = False) -> None:
        if self.backend is None:
            return
        now = time.monotonic()
        if not force and now - self._last_recovery < 60.0:
            return
        self._last_recovery = now
        try:
            reinit = getattr(self.backend, "reinitialize", None)
            if callable(reinit):
                await asyncio.to_thread(reinit)
            else:
                await asyncio.to_thread(self.backend.close)
                await asyncio.to_thread(self.backend.initialize)
            self.detector.reset()
            self._empty_captures = 0
            self.stats.recoveries += 1
            self.stats.last_error = None
            logger.info("capture backend reinitialized (%s)", reason)
        except Exception as exc:  # noqa: BLE001 - reported, next tick retries
            self.stats.last_error = f"recovery failed: {type(exc).__name__}: {exc}"
            logger.warning("capture recovery failed (%s): %s", reason, exc)

    async def capture_now(self) -> int:
        """Capture immediately, bypassing the interval (still privacy-filtered)."""
        if self.backend is None:
            return 0
        self._pause_reason = None
        try:
            frames = await asyncio.to_thread(self.backend.capture)
        except Exception as exc:  # noqa: BLE001
            self.stats.capture_errors += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("manual capture failed")
            return 0
        for frame in frames:
            await self.queue.put(frame)
        return len(frames)

    # -- frame pipeline --------------------------------------------------
    async def _consume_frames(self) -> None:
        while not self._stop.is_set():
            try:
                frame = await self.queue.get()
            except asyncio.CancelledError:
                raise
            try:
                await self.process_frame(frame)
            except asyncio.CancelledError:
                raise
            except Exception:  # pragma: no cover - defensive
                logger.exception("frame processing error")

    async def process_frame(self, frame: ScreenFrame) -> Snapshot | None:
        """Process one frame; returns the stored snapshot (or None if skipped)."""
        if self.privacy.is_window_excluded(frame.application, frame.window_title):
            self.stats.skipped_excluded += 1
            return None

        image = frame.to_pil()
        ex_hash = exact_hash(frame)
        p_hash = perceptual_hash(image)
        decision = self.detector.evaluate(
            frame.screen_id, ex_hash, p_hash, frame.timestamp_ms
        )
        ocr_text: str | None = None
        if not decision.keep and decision.reason == "needs-ocr" and self._ocr_available:
            ocr_text, _blocks = await self._run_ocr(image)
            decision = self.detector.evaluate(
                frame.screen_id, ex_hash, p_hash, frame.timestamp_ms, ocr_text
            )
        if not decision.keep:
            self.stats.skipped_duplicate += 1
            return None

        snapshot_id = uuid.uuid4().hex
        saved = self.images.save_image(image, snapshot_id, timestamp_ms=frame.timestamp_ms)
        snapshot = Snapshot(
            id=snapshot_id,
            timestamp_ms=frame.timestamp_ms,
            screen_id=frame.screen_id,
            image_path=saved.image_path,
            thumbnail_path=saved.thumbnail_path,
            image_hash=saved.image_hash,
            perceptual_hash=p_hash,
            application=frame.application,
            window_title=frame.window_title,
            width=saved.width,
            height=saved.height,
            ocr_status="PENDING" if self._ocr_available else "DONE",
            embedding_status="PENDING",
        )
        self.metadata.insert(snapshot)
        self.stats.snapshots_created += 1

        ocr_status = "DONE"
        blocks = []
        if self._ocr_available:
            text, blocks = await self._run_ocr(image)
            if text is None:
                ocr_status = "FAILED"
                self.stats.ocr_failures += 1
            else:
                ocr_text = text

        if ocr_status == "DONE" and ocr_text:
            matches = self.privacy.scan(ocr_text)
            if matches:
                if self.privacy.policy() == "redact":
                    ocr_text, blocks = await self._redact_snapshot(
                        snapshot, image, blocks, ocr_text
                    )
                    self.stats.redacted += 1
                else:
                    self._discard_snapshot(snapshot)
                    self.stats.skipped_sensitive += 1
                    logger.info("snapshot skipped: sensitive content (%s)",
                                ",".join(sorted({m.kind for m in matches})))
                    return None

        if ocr_status == "FAILED":
            self.metadata.set_ocr_status(snapshot_id, "FAILED", "OCR failed after retries")
        else:
            self.metadata.update_ocr(
                snapshot_id, blocks, ocr_text or "", "DONE",
            )
            self.detector.update_ocr(frame.screen_id, ocr_text or "")

        self.tasks.enqueue(
            snapshot_id,
            self.task_key,
            max_attempts=self.config.embedding.max_retries,
        )
        self.metadata.set_setting(LAST_CAPTURE_KEY, str(frame.timestamp_ms))
        return snapshot

    async def _run_ocr(self, image) -> tuple[str | None, list]:
        if self.ocr_worker is None:
            return "", []
        try:
            array = np.asarray(image.convert("RGB"))
            result = await self.ocr_worker.recognize_with_retry(array)
            return result.text, list(result.blocks)
        except Exception as exc:  # noqa: BLE001 - keep screenshot, record failure
            self.stats.ocr_failures += 1
            logger.warning("OCR failed: %s", exc)
            return None, []

    async def _redact_snapshot(self, snapshot: Snapshot, image, blocks: list,
                               ocr_text: str) -> tuple[str, list]:
        matches = self.privacy.scan(ocr_text)
        redacted = self.privacy.redact_ocr(blocks)
        if redacted.masked_blocks:
            masked_image = await asyncio.to_thread(
                redact_image, image, blocks, redacted.masked_blocks
            )
            saved = await asyncio.to_thread(
                self.images.save_image, masked_image, snapshot.id,
                timestamp_ms=snapshot.timestamp_ms,
            )
            self.metadata.db.execute(
                "UPDATE snapshots SET image_hash=?, image_bytes=? WHERE id=?",
                (saved.image_hash, saved.image_bytes, snapshot.id),
            )
            snapshot.image_hash = saved.image_hash
        self.detector.update_ocr(snapshot.screen_id, redacted.text)
        return redacted.text, redacted.blocks

    def _discard_snapshot(self, snapshot: Snapshot) -> None:
        self.tasks.cancel_snapshot(snapshot.id)
        self.images.delete_snapshot_files(snapshot.image_path, snapshot.thumbnail_path)
        self.metadata.hard_delete(snapshot.id)

    # -- status ----------------------------------------------------------
    def status(self) -> dict:
        counts = self.tasks.counts()
        if self._initializing:
            backend_state = "starting"
        elif self.stats.backend not in ("", "none", "unknown"):
            backend_state = "ready"
        else:
            backend_state = "unavailable"
        return {
            "running": self.running and not self.paused,
            "paused": self.paused,
            "paused_reason": self._pause_reason,
            "consent_granted": self.consent_granted(),
            "backend": self.stats.backend,
            "backend_state": backend_state,
            "interval_seconds": self.config.capture.interval_seconds,
            "capture_enabled": self.config.capture.enabled,
            "last_capture_ms": self.stats.last_capture_ms,
            "queue_size": self.queue.qsize(),
            "queue_dropped": self.queue.dropped,
            "dedup": self.detector.stats.as_dict(),
            "stats": {
                "frames_captured": self.stats.frames_captured,
                "snapshots_created": self.stats.snapshots_created,
                "skipped_excluded": self.stats.skipped_excluded,
                "skipped_duplicate": self.stats.skipped_duplicate,
                "skipped_sensitive": self.stats.skipped_sensitive,
                "redacted": self.stats.redacted,
                "ocr_failures": self.stats.ocr_failures,
                "capture_errors": self.stats.capture_errors,
                "recoveries": self.stats.recoveries,
            },
            "tasks": counts,
            "pending_tasks": counts.get("PENDING", 0) + counts.get("RUNNING", 0),
            "last_error": self.stats.last_error,
        }


class CaptureServiceThread:
    """Small helper for tests/tools that need the service outside asyncio."""

    def __init__(self, service: CaptureService) -> None:
        self.service = service
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> None:
        def run() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(self.service.run())

        self._thread = threading.Thread(target=run, name="recall-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.service.stop()
        if self._thread is not None:
            self._thread.join(timeout=10)
