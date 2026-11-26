"""Core snapshot / frame / OCR data model (shared by capture, storage, UI)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum


class SnapshotStatus(StrEnum):
    CAPTURED = "CAPTURED"
    OCR_PENDING = "OCR_PENDING"
    OCR_DONE = "OCR_DONE"
    EMBEDDING_PENDING = "EMBEDDING_PENDING"
    EMBEDDING_RUNNING = "EMBEDDING_RUNNING"
    INDEXED = "INDEXED"
    OCR_FAILED = "OCR_FAILED"
    EMBEDDING_FAILED = "EMBEDDING_FAILED"
    DELETED = "DELETED"


OCR_STATUSES = ("PENDING", "DONE", "FAILED")
EMBEDDING_STATUSES = ("PENDING", "RUNNING", "DONE", "FAILED", "SKIPPED")


@dataclass(frozen=True)
class WindowInfo:
    application: str | None = None
    window_title: str | None = None
    pid: int | None = None


@dataclass(frozen=True)
class ScreenFrame:
    """One captured monitor frame in tightly packed RGB888."""

    screen_id: str
    width: int
    height: int
    rgb: bytes
    timestamp_ms: int
    application: str | None = None
    window_title: str | None = None

    def __post_init__(self) -> None:
        expected = self.width * self.height * 3
        if len(self.rgb) != expected:
            raise ValueError(f"rgb buffer size {len(self.rgb)} != {expected}")

    def to_pil(self):  # pragma: no cover - thin wrapper
        from PIL import Image

        return Image.frombytes("RGB", (self.width, self.height), self.rgb)


@dataclass(frozen=True)
class OCRBlock:
    text: str
    confidence: float
    bbox: list[tuple[float, float]]

    def to_dict(self) -> dict:
        return {"text": self.text, "confidence": self.confidence, "bbox": self.bbox}

    @staticmethod
    def from_dict(raw: dict) -> "OCRBlock":
        return OCRBlock(
            text=str(raw["text"]),
            confidence=float(raw["confidence"]),
            bbox=[(float(p[0]), float(p[1])) for p in raw["bbox"]],
        )


@dataclass(frozen=True)
class OCRResult:
    text: str
    blocks: list[OCRBlock] = field(default_factory=list)
    duration_ms: float = 0.0
    model_version: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "blocks": [b.to_dict() for b in self.blocks],
            "duration_ms": self.duration_ms,
            "model_version": self.model_version,
        }

    @staticmethod
    def from_dict(raw: dict) -> "OCRResult":
        return OCRResult(
            text=str(raw.get("text", "")),
            blocks=[OCRBlock.from_dict(b) for b in raw.get("blocks", [])],
            duration_ms=float(raw.get("duration_ms", 0.0)),
            model_version=str(raw.get("model_version", "unknown")),
        )


@dataclass
class Snapshot:
    id: str
    timestamp_ms: int
    screen_id: str
    image_path: str
    image_hash: str
    perceptual_hash: str
    ocr_text: str = ""
    ocr_blocks: list[OCRBlock] = field(default_factory=list)
    ocr_status: str = "PENDING"
    embedding_status: str = "PENDING"
    embedding_fingerprint: str | None = None
    application: str | None = None
    window_title: str | None = None
    thumbnail_path: str | None = None
    canonical_snapshot_id: str | None = None
    width: int = 0
    height: int = 0
    deleted: bool = False

    @property
    def status(self) -> str:
        """Best-effort lifecycle status derived from the two pipeline stages."""
        if self.deleted:
            return SnapshotStatus.DELETED
        if self.ocr_status == "FAILED":
            return SnapshotStatus.OCR_FAILED
        if self.embedding_status == "FAILED":
            return SnapshotStatus.EMBEDDING_FAILED
        if self.embedding_status == "DONE":
            return SnapshotStatus.INDEXED
        if self.embedding_status == "RUNNING":
            return SnapshotStatus.EMBEDDING_RUNNING
        if self.ocr_status == "PENDING":
            return SnapshotStatus.OCR_PENDING
        return SnapshotStatus.EMBEDDING_PENDING

    def ocr_blocks_json(self) -> str:
        return json.dumps([b.to_dict() for b in self.ocr_blocks], ensure_ascii=False)
