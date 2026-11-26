"""OCR worker: keeps model loading off the capture/UI threads."""

from __future__ import annotations

import asyncio
import logging
import threading

import numpy as np

from recall.config import OCRConfig
from recall.models.snapshot import OCRBlock, OCRResult

logger = logging.getLogger(__name__)


class OCRWorker:
    """Runs OCR in a bounded thread pool.

    ONNX Runtime releases the GIL during inference, and each thread lazily
    loads its own engine instance; the UI and capture loops never block on
    model loading or inference.
    """

    def __init__(self, config: OCRConfig, *, engine_factory=None) -> None:
        self.config = config
        self._engine_factory = engine_factory
        self._local = threading.local()
        self._semaphore = threading.BoundedSemaphore(config.workers)
        self._closed = False
        self._executor = None

    def _engine(self):
        engine = getattr(self._local, "engine", None)
        if engine is None:
            if self._engine_factory is not None:
                engine = self._engine_factory()
            else:
                from recall.ocr.rapidocr_engine import RapidOCREngine

                engine = RapidOCREngine(
                    min_confidence=self.config.min_confidence,
                    languages=self.config.languages,
                )
            self._local.engine = engine
        return engine

    def _run(self, image: np.ndarray) -> OCRResult:
        with self._semaphore:
            return self._engine().recognize(image)

    async def recognize(self, image: np.ndarray) -> OCRResult:
        if self._closed:
            raise RuntimeError("OCR worker is closed")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._run, image)

    async def recognize_with_retry(self, image: np.ndarray) -> OCRResult:
        attempts = max(1, self.config.max_retries + 1)
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return await self.recognize(image)
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                logger.warning("OCR attempt %d/%d failed: %s", attempt + 1, attempts, exc)
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(2.0, 0.2 * (2 ** attempt)))
        assert last_error is not None
        raise last_error

    def close(self) -> None:
        self._closed = True
        engine = getattr(self._local, "engine", None)
        if engine is not None:
            try:
                engine.close()
            except Exception:  # pragma: no cover
                pass
            self._local.engine = None


def empty_result() -> OCRResult:
    return OCRResult(text="", blocks=[], duration_ms=0.0, model_version="none")


def blocks_to_text(blocks: list[OCRBlock]) -> str:
    return "\n".join(block.text for block in blocks)
