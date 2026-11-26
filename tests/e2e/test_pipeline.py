"""End-to-end pipeline: mock screen -> OCR -> queue -> mock server -> LanceDB -> search."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from recall.capture.backends.mock import MockCaptureBackend
from recall.config import AppConfig
from recall.embedding.client import EmbeddingClient
from recall.models.snapshot import OCRBlock, OCRResult
from recall.ocr.worker import OCRWorker
from recall.service.facade import Recall
from tests.conftest import MockEmbeddingServer

OCR_TEXT = "ERROR: GPU initialization error code 0x1F"


class FakeEngine:
    model_version = "fake"

    def recognize(self, image):
        return OCRResult(
            text=OCR_TEXT,
            blocks=[OCRBlock(OCR_TEXT, 0.95, [(10, 10), (500, 10), (500, 40), (10, 40)])],
            duration_ms=1.0,
            model_version="fake",
        )

    def close(self):
        pass


def e2e_config(tmp_path) -> AppConfig:
    return AppConfig.model_validate({
        "capture": {"enabled": True, "backend": "mock", "interval_seconds": 0.1,
                    "max_queue_size": 4, "keyframe_interval_seconds": 60},
        "storage": {"data_dir": str(tmp_path / "data"), "quota_gb": 1},
        "embedding": {"max_image_pixels": 200000},
        "privacy": {"require_consent": True},
    })


@pytest.mark.e2e
async def test_full_pipeline_search_and_delete(tmp_path):
    server = MockEmbeddingServer()
    config = e2e_config(tmp_path)
    client = EmbeddingClient(config.embedding, transport=server.transport())
    backend = MockCaptureBackend(width=640, height=400, monitors=1)
    facade = Recall(config, client=client, backend=backend)
    facade.capture.ocr_worker = OCRWorker(config.ocr, engine_factory=lambda: FakeEngine())
    facade.capture._ocr_available = True
    facade.grant_consent()
    stop = asyncio.Event()
    workers = await facade.start_workers(stop)
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if facade.metadata.stats().indexed >= 2:
                break
            await asyncio.sleep(0.2)
        stats = facade.metadata.stats()
        assert stats.snapshots >= 2, "capture did not produce snapshots"
        assert stats.indexed >= 2, "pipeline did not index snapshots"

        results = await facade.search("GPU initialization error")
        assert results, "semantic query returned no results"
        assert results[0].ocr_text.startswith("ERROR")
        assert results[0].similarity > 0.3

        timeline = facade.timeline(0, int(time.time() * 1000) + 1000)
        assert len(timeline) >= 2
        deleted_id = results[0].snapshot_id
        assert facade.delete_snapshot(deleted_id) is True
        again = await facade.search("GPU initialization error")
        assert all(r.snapshot_id != deleted_id for r in again)
        assert facade.metadata.get(deleted_id) is None
        store = facade.current_vector_store()
        assert store is not None
        remaining_ids = {s.id for s in facade.timeline(0, int(time.time() * 1000) + 1000)}
        assert deleted_id not in remaining_ids
    finally:
        facade.capture.stop()
        facade.embedding_worker.stop()
        stop.set()
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await facade.aclose()


@pytest.mark.e2e
async def test_pipeline_survives_embedding_outage(tmp_path):
    config = e2e_config(tmp_path)
    server = MockEmbeddingServer()
    client = EmbeddingClient(config.embedding, transport=server.transport())
    facade = Recall(config, client=client,
                    backend=MockCaptureBackend(width=320, height=200))
    facade.capture.ocr_worker = OCRWorker(config.ocr, engine_factory=lambda: FakeEngine())
    facade.capture._ocr_available = True
    facade.grant_consent()
    try:
        # Offline phase: capture + OCR still work, tasks stay pending.
        from recall.embedding.client import EmbeddingClient as Client
        from tests.conftest import FailTransport

        offline = Client(config.embedding, transport=FailTransport())
        facade.client = offline
        facade.embedding_worker.client = offline
        facade.capture.tasks.requeue_expired()
        backend = MockCaptureBackend(width=320, height=200)
        for _ in range(3):
            frames = backend.capture()
            await facade.capture.process_frame(frames[0])
            await asyncio.sleep(0.05)
        assert facade.tasks.count("PENDING") >= 1
        await offline.close()

        # Recovery with the working client: same tasks become indexed.
        facade.embedding_worker.client = client
        facade.client = client
        pending = facade.tasks.count("PENDING")
        assert pending >= 1
        for _ in range(pending):
            task = facade.tasks.claim("recovery")
            if not task:
                break
            await facade.embedding_worker._process(task[0])
        assert facade.metadata.stats().indexed >= 1
    finally:
        await facade.aclose()
