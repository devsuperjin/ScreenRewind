from __future__ import annotations

import pytest
from PIL import Image

from recall.capture.backends.mock import MockCaptureBackend
from recall.capture.service import CaptureService
from recall.models.snapshot import OCRBlock, OCRResult, ScreenFrame
from recall.ocr.worker import OCRWorker
from recall.storage.db import Database
from recall.storage.image_store import ImageStore
from recall.storage.metadata_store import MetadataStore
from recall.storage.task_store import TaskStore


class FakeEngine:
    model_version = "fake"

    def __init__(self, text="ERROR: GPU initialization error code 0x1F"):
        self.text = text

    def recognize(self, image):
        return OCRResult(self.text, [OCRBlock(self.text, 0.9,
                                              [(1, 1), (50, 1), (50, 20), (1, 20)])],
                         1.0, "fake")

    def close(self):
        pass


def build(config, text="ERROR: GPU initialization error code 0x1F"):
    db = Database(config.data_path() / "metadata.db")
    metadata = MetadataStore(db)
    images = ImageStore(config.data_path())
    tasks = TaskStore(db)
    worker = OCRWorker(config.ocr, engine_factory=lambda: FakeEngine(text))
    service = CaptureService(config, MockCaptureBackend(), metadata, images, tasks, worker,
                             task_key="model@rev")
    return service, metadata, tasks, images, db


def frame(app="MockTerminal", title="t", text="hello", ts=1000) -> ScreenFrame:
    image = Image.new("RGB", (200, 100), (20, 20, 20))
    image.paste((250, 250, 250), (10, 10, 80, 40))
    if text:
        from PIL import ImageDraw

        ImageDraw.Draw(image).text((12, 12), text, fill=(255, 255, 255))
    return ScreenFrame("m0", 200, 100, image.tobytes(), ts, app, title)


async def test_process_frame_creates_snapshot_and_task(config):
    service, metadata, tasks, images, db = build(config)
    snapshot = await service.process_frame(frame())
    assert snapshot is not None
    stored = metadata.get(snapshot.id)
    assert stored is not None
    assert stored.ocr_text.startswith("ERROR")
    assert stored.ocr_status == "DONE"
    assert stored.embedding_status == "PENDING"
    assert tasks.count("PENDING") == 1
    assert images.resolve(stored.image_path).exists()
    db.close()


async def test_duplicate_frame_is_skipped(config):
    service, metadata, _, _, db = build(config)
    first = await service.process_frame(frame(ts=1000))
    second = await service.process_frame(frame(ts=2000))
    assert first is not None
    assert second is None
    assert service.stats.skipped_duplicate == 1
    db.close()


async def test_excluded_application_is_skipped(config):
    config = config.model_copy(update={
        "privacy": config.privacy.model_copy(update={"excluded_applications": ["KeePassXC"]})
    })
    service, metadata, _, _, db = build(config)
    assert await service.process_frame(frame(app="KeePassXC")) is None
    assert service.stats.skipped_excluded == 1
    db.close()


async def test_sensitive_content_skips_snapshot(config):
    service, metadata, _, _, db = build(config, text="password: hunter2secret")
    result = await service.process_frame(frame(ts=5000))
    assert result is None
    assert service.stats.skipped_sensitive == 1
    assert metadata.stats().snapshots == 0
    db.close()


async def test_sensitive_content_redacts_when_configured(config):
    config = config.model_copy(update={
        "privacy": config.privacy.model_copy(update={"sensitive_content_policy": "redact"})
    })
    service, metadata, _, images, db = build(config, text="password: hunter2secret")
    snapshot = await service.process_frame(frame(ts=6000))
    assert snapshot is not None
    stored = metadata.get(snapshot.id)
    assert "hunter2" not in stored.ocr_text
    assert "[REDACTED]" in stored.ocr_text
    assert service.stats.redacted == 1
    from PIL import Image as PILImage

    with PILImage.open(images.resolve(stored.image_path)) as image:
        assert image.size == (200, 100)
    db.close()


async def test_ocr_failure_keeps_snapshot(config):
    class BrokenEngine(FakeEngine):
        def recognize(self, image):
            raise RuntimeError("ocr exploded")

    db = Database(config.data_path() / "metadata.db")
    metadata = MetadataStore(db)
    tasks = TaskStore(db)
    service = CaptureService(config, MockCaptureBackend(), metadata,
                             ImageStore(config.data_path()), tasks,
                             OCRWorker(config.ocr, engine_factory=lambda: BrokenEngine()),
                             task_key="k")
    snapshot = await service.process_frame(frame(ts=7000))
    assert snapshot is not None
    stored = metadata.get(snapshot.id)
    assert stored.ocr_status == "FAILED"
    assert stored.status == "OCR_FAILED"
    assert tasks.count("PENDING") == 1
    db.close()


async def test_status_payload(config):
    service, _, _, _, db = build(config)
    status = service.status()
    assert status["backend"] == "none"  # backend is set in run(), not constructor
    assert "tasks" in status and "dedup" in status
    db.close()
