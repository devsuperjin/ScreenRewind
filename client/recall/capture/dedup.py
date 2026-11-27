"""Change detection: exact hash, perceptual hash, OCR-aware text changes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from recall.config import DeduplicationConfig
from recall.storage.image_store import hamming_distance

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-./:]{2,}")


@dataclass
class FrameState:
    exact_hash: str
    perceptual_hash: str
    ocr_text: str
    timestamp_ms: int


@dataclass
class DedupDecision:
    keep: bool
    reason: str


@dataclass
class DedupStats:
    captured: int = 0
    kept: int = 0
    skipped_exact: int = 0
    skipped_similar: int = 0
    kept_ocr_change: int = 0
    kept_keyframe: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "captured": self.captured,
            "kept": self.kept,
            "skipped_exact": self.skipped_exact,
            "skipped_similar": self.skipped_similar,
            "kept_ocr_change": self.kept_ocr_change,
            "kept_keyframe": self.kept_keyframe,
        }


def important_tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text or "")}


def important_text_changed(old_text: str, new_text: str) -> bool:
    """Return True when text changed in a way worth keeping a screenshot for.

    Numbers, error codes, commands and identifiers count as important. Pure
    whitespace/punctuation or clock-only noise does not.
    """
    old_tokens = important_tokens(old_text)
    new_tokens = important_tokens(new_text)
    if old_tokens == new_tokens:
        return False
    added = new_tokens - old_tokens
    removed = old_tokens - new_tokens
    changed = added | removed
    if not changed:
        return False
    for token in changed:
        if any(ch.isdigit() for ch in token):
            return True
        if len(token) >= 4:
            return True
    return False


class ChangeDetector:
    """Per-screen state machine implementing the three dedup levels."""

    def __init__(self, config: DeduplicationConfig,
                 keyframe_interval_seconds: float = 60.0) -> None:
        self.config = config
        self.keyframe_interval_seconds = keyframe_interval_seconds
        self.stats = DedupStats()
        self._state: dict[str, FrameState] = {}
        self._force_next = False

    def reset(self) -> None:
        self._state.clear()

    def force_keep_next(self) -> None:
        """Keep the next frame regardless of similarity (used when resuming)."""
        self._force_next = True

    def evaluate(self, screen_id: str, exact_hash: str, perceptual_hash: str,
                 timestamp_ms: int, ocr_text: str | None = None) -> DedupDecision:
        self.stats.captured += 1
        if self._force_next:
            self._force_next = False
            self._accept(screen_id, exact_hash, perceptual_hash, timestamp_ms, ocr_text)
            self.stats.kept += 1
            return DedupDecision(True, "resumed")
        previous = self._state.get(screen_id)

        # Periodic keyframe: always allow one screenshot per interval.
        if previous is not None:
            elapsed = timestamp_ms - previous.timestamp_ms
            if elapsed >= self.keyframe_interval_seconds * 1000:
                self._accept(screen_id, exact_hash, perceptual_hash, timestamp_ms, ocr_text)
                self.stats.kept_keyframe += 1
                return DedupDecision(True, "keyframe")

        if previous is None:
            self._accept(screen_id, exact_hash, perceptual_hash, timestamp_ms, ocr_text)
            self.stats.kept += 1
            return DedupDecision(True, "first-frame")

        # Level 1: exact pixel hash.
        if self.config.exact_hash and exact_hash == previous.exact_hash:
            self.stats.skipped_exact += 1
            return DedupDecision(False, "exact-duplicate")

        # Level 2: perceptual hash.
        if self.config.perceptual_hash:
            try:
                distance = hamming_distance(perceptual_hash, previous.perceptual_hash)
            except ValueError:
                distance = 64
            if distance <= self.config.phash_threshold:
                # Level 3: OCR-aware change detection.
                if self.config.ocr_aware and ocr_text is None:
                    return DedupDecision(False, "needs-ocr")
                if self.config.ocr_aware and important_text_changed(previous.ocr_text, ocr_text):
                    self._accept(screen_id, exact_hash, perceptual_hash, timestamp_ms,
                                 ocr_text)
                    self.stats.kept_ocr_change += 1
                    return DedupDecision(True, "ocr-change")
                self.stats.skipped_similar += 1
                return DedupDecision(False, f"perceptually-similar({distance})")

        self._accept(screen_id, exact_hash, perceptual_hash, timestamp_ms,
                     ocr_text if ocr_text is not None else previous.ocr_text)
        self.stats.kept += 1
        return DedupDecision(True, "changed")

    def _accept(self, screen_id: str, exact_hash: str, perceptual_hash: str,
                timestamp_ms: int, ocr_text: str | None) -> None:
        self._state[screen_id] = FrameState(
            exact_hash=exact_hash,
            perceptual_hash=perceptual_hash,
            ocr_text=ocr_text or "",
            timestamp_ms=timestamp_ms,
        )

    def update_ocr(self, screen_id: str, ocr_text: str) -> None:
        state = self._state.get(screen_id)
        if state is not None:
            state.ocr_text = ocr_text
