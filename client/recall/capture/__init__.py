from recall.capture.backend import (
    CaptureBackend,
    CaptureBackendUnavailable,
    create_backend,
    detect_backend_kind,
)
from recall.capture.dedup import ChangeDetector, important_text_changed
from recall.capture.privacy import PrivacyFilter, scan_text, screen_locked
from recall.capture.scheduler import BoundedFrameQueue, CaptureScheduler

__all__ = [
    "BoundedFrameQueue",
    "CaptureBackend",
    "CaptureBackendUnavailable",
    "CaptureScheduler",
    "ChangeDetector",
    "PrivacyFilter",
    "create_backend",
    "detect_backend_kind",
    "important_text_changed",
    "scan_text",
    "screen_locked",
]
