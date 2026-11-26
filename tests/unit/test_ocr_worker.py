from __future__ import annotations

import asyncio

import pytest

from recall.config import OCRConfig
from recall.models.snapshot import OCRBlock, OCRResult
from recall.ocr.engine import build_result
from recall.ocr.worker import OCRWorker


def block(text: str, conf: float, y: float = 0, x: float = 0) -> OCRBlock:
    return OCRBlock(text, conf, [(x, y), (x + 100, y), (x + 100, y + 20), (x, y + 20)])


def test_build_result_filters_confidence_and_sorts():
    raw = [
        block("second line", 0.9, y=100),
        block("low confidence", 0.2, y=50),
        block("first line", 0.8, y=10),
    ]
    result = build_result(raw, min_confidence=0.5, duration_ms=3.0, model_version="t")
    assert result.text.splitlines() == ["first line", "second line"]
    assert all(b.confidence >= 0.5 for b in result.blocks)
    assert result.model_version == "t"


def test_build_result_empty():
    result = build_result([], min_confidence=0.5, duration_ms=0.0, model_version="t")
    assert result.text == ""
    assert result.blocks == []


class FakeEngine:
    model_version = "fake"

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result

    def close(self):
        pass


async def test_worker_uses_engine_and_serializes():
    expected = OCRResult("hello", [block("hello", 0.9)], 1.0, "fake")
    worker = OCRWorker(OCRConfig(workers=1), engine_factory=lambda: FakeEngine(expected))
    import numpy as np

    image = np.zeros((10, 10, 3), dtype=np.uint8)
    results = await asyncio.gather(*(worker.recognize(image) for _ in range(3)))
    assert all(r.text == "hello" for r in results)
    worker.close()
    with pytest.raises(RuntimeError):
        await worker.recognize(image)


async def test_worker_retries_then_raises():
    worker = OCRWorker(OCRConfig(max_retries=2),
                       engine_factory=lambda: FakeEngine(error=RuntimeError("boom")))
    import numpy as np

    with pytest.raises(RuntimeError):
        await worker.recognize_with_retry(np.zeros((4, 4, 3), dtype=np.uint8))
    worker.close()
