"""Privacy filter: exclusions, sensitive-content detection, redaction, lock state.

Limits must be stated honestly: pattern-based detection cannot guarantee that
every secret is found. The default policy is fail-closed (skip the snapshot).
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import subprocess
from dataclasses import dataclass

from recall.config import PrivacyConfig
from recall.models.snapshot import OCRBlock

logger = logging.getLogger(__name__)

REDACTED = "[REDACTED]"


@dataclass(frozen=True)
class SensitiveMatch:
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class RedactionResult:
    text: str
    blocks: list[OCRBlock]
    masked_blocks: list[int]


_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b")),
    ("password", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|token|api[_ -]?key)\b\s*[:=]\s*\S{4,}"
    )),
    ("credit-card", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("ssh-passphrase", re.compile(r"(?i)\bpassphrase\b\s*[:=]\s*\S{4,}")),
]


def _luhn(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def scan_text(text: str) -> list[SensitiveMatch]:
    if not text:
        return []
    matches: list[SensitiveMatch] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            if kind == "credit-card" and not _luhn(match.group(0)):
                continue
            matches.append(SensitiveMatch(kind=kind, start=match.start(), end=match.end()))
    matches.sort(key=lambda m: m.start)
    return matches


class PrivacyFilter:
    def __init__(self, config: PrivacyConfig) -> None:
        self.config = config
        self._excluded_patterns = [p for p in config.excluded_window_patterns if p]
        self._compiled = []
        for pattern in self._excluded_patterns:
            try:
                self._compiled.append(re.compile(pattern, re.IGNORECASE))
            except re.error as exc:
                logger.warning("ignoring invalid window exclusion pattern %r: %s", pattern, exc)
        self._excluded_apps = [a.lower() for a in config.excluded_applications if a]

    def is_window_excluded(self, application: str | None, title: str | None) -> bool:
        if application:
            app = application.lower()
            for pattern in self._excluded_apps:
                if fnmatch.fnmatch(app, pattern) or app == pattern:
                    return True
            if application in self.config.excluded_applications:
                return True
        if title:
            if title in self._excluded_patterns:
                return True
            for regex in self._compiled:
                if regex.search(title):
                    return True
        return False

    def scan(self, text: str) -> list[SensitiveMatch]:
        return scan_text(text)

    def policy(self) -> str:
        return self.config.sensitive_content_policy

    def redact_ocr(self, blocks: list[OCRBlock]) -> RedactionResult:
        masked: list[int] = []
        redacted_blocks: list[OCRBlock] = []
        texts: list[str] = []
        for index, block in enumerate(blocks):
            if scan_text(block.text):
                masked.append(index)
                redacted_blocks.append(
                    OCRBlock(text=REDACTED, confidence=block.confidence, bbox=block.bbox)
                )
                texts.append(REDACTED)
            else:
                redacted_blocks.append(block)
                texts.append(block.text)
        return RedactionResult(text="\n".join(texts), blocks=redacted_blocks,
                               masked_blocks=masked)


def redact_image(image, blocks: list[OCRBlock], masked_blocks: list[int]):
    """Paint over masked OCR blocks so pixels and text are redacted together."""
    from PIL import ImageDraw

    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for index in masked_blocks:
        if index >= len(blocks):
            continue
        points = blocks[index].bbox
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        draw.rectangle([min(xs), min(ys), max(xs), max(ys)], fill=(0, 0, 0))
    return canvas


def screen_locked() -> bool:
    """Best-effort screen-lock detection via logind. False when unknown."""
    session_id = os.environ.get("XDG_SESSION_ID")
    if not session_id:
        try:
            session_id = subprocess.run(
                ["loginctl", "show-user", str(os.getuid()), "-p", "Display", "--value"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return False
    if not session_id:
        return False
    try:
        out = subprocess.run(
            ["loginctl", "show-session", session_id, "-p", "LockedHint", "--value"],
            capture_output=True, text=True, timeout=2,
        )
        return out.stdout.strip().lower() in ("yes", "true")
    except (OSError, subprocess.SubprocessError):
        return False
