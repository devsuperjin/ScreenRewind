"""RapidOCR (PP-OCR mobile, ONNX Runtime CPU) engine wrapper.

The model is loaded exactly once per worker and reused for every frame.
"""

from __future__ import annotations

import importlib.metadata
import logging
import time

from recall.models.snapshot import OCRBlock, OCRResult
from recall.ocr.engine import build_result

logger = logging.getLogger(__name__)


class RapidOCREngine:
    def __init__(self, *, min_confidence: float = 0.5, languages: list[str] | None = None) -> None:
        self.min_confidence = min_confidence
        self.languages = languages or ["zh", "en"]
        self._engine = None
        try:
            self.model_version = "rapidocr-" + importlib.metadata.version("rapidocr-onnxruntime")
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover
            self.model_version = "rapidocr-unknown"

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:  # pragma: no cover - install issue
            raise RuntimeError(
                "rapidocr-onnxruntime is not installed; run `uv sync`"
            ) from exc
        self._engine = RapidOCR()
        logger.info("RapidOCR loaded (%s)", self.model_version)

    def recognize(self, image) -> OCRResult:
        self._ensure_loaded()
        started = time.perf_counter()
        result, _elapse = self._engine(image)
        duration_ms = (time.perf_counter() - started) * 1000
        blocks: list[OCRBlock] = []
        for entry in result or []:
            try:
                box, text, confidence = entry[0], entry[1], float(entry[2])
            except (TypeError, ValueError, IndexError):
                continue
            bbox = [(float(point[0]), float(point[1])) for point in box]
            blocks.append(OCRBlock(text=str(text), confidence=confidence, bbox=bbox))
        return build_result(
            blocks,
            min_confidence=self.min_confidence,
            duration_ms=duration_ms,
            model_version=self.model_version,
        )

    def close(self) -> None:
        self._engine = None
