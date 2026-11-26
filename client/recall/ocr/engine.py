"""OCR engine contract and shared result post-processing."""

from __future__ import annotations

import re
from typing import Protocol

from recall.models.snapshot import OCRBlock, OCRResult

_WHITESPACE = re.compile(r"[ \t]+")


class OCREngine(Protocol):
    model_version: str

    def recognize(self, image) -> OCRResult: ...

    def close(self) -> None: ...


def build_result(raw_blocks: list[OCRBlock], *, min_confidence: float,
                 duration_ms: float, model_version: str) -> OCRResult:
    """Filter low-confidence blocks and join text in reading order."""
    kept = [b for b in raw_blocks if b.confidence >= min_confidence and b.text.strip()]
    kept.sort(key=lambda b: (round(min(p[1] for p in b.bbox) / 10), min(p[0] for p in b.bbox)))
    lines: list[str] = []
    for block in kept:
        cleaned = _WHITESPACE.sub(" ", block.text).strip()
        if cleaned:
            lines.append(cleaned)
    return OCRResult(
        text="\n".join(lines),
        blocks=kept,
        duration_ms=duration_ms,
        model_version=model_version,
    )


def normalize_text(text: str) -> str:
    return " ".join(_WHITESPACE.sub(" ", (text or "").strip()).split())
