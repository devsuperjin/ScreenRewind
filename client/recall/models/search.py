"""Search request/result model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchFilters:
    start_timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    application: str | None = None
    screen_id: str | None = None

    def is_empty(self) -> bool:
        return not any(
            (
                self.start_timestamp_ms is not None,
                self.end_timestamp_ms is not None,
                self.application,
                self.screen_id,
            )
        )


@dataclass(frozen=True)
class SearchResult:
    snapshot_id: str
    similarity: float
    distance: float
    timestamp_ms: int
    application: str | None
    image_path: str
    thumbnail_path: str | None
    ocr_text: str
    screen_id: str = ""
    window_title: str | None = None

    def to_dict(self) -> dict:
        return {
            "snapshot_id": self.snapshot_id,
            "similarity": self.similarity,
            "distance": self.distance,
            "timestamp_ms": self.timestamp_ms,
            "application": self.application,
            "image_path": self.image_path,
            "thumbnail_path": self.thumbnail_path,
            "ocr_text": self.ocr_text,
            "screen_id": self.screen_id,
            "window_title": self.window_title,
        }
