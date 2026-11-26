"""Capture backend contract and session auto-detection."""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

from recall.models.snapshot import ScreenFrame, WindowInfo


class CaptureBackendUnavailable(RuntimeError):
    """Raised when no usable capture backend exists in this session."""


@runtime_checkable
class CaptureBackend(Protocol):
    name: str

    def initialize(self) -> None: ...

    def capture(self) -> list[ScreenFrame]: ...

    def get_active_window(self) -> WindowInfo | None: ...

    def close(self) -> None: ...


def detect_session() -> dict[str, str | None]:
    return {
        "XDG_SESSION_TYPE": os.environ.get("XDG_SESSION_TYPE"),
        "DISPLAY": os.environ.get("DISPLAY"),
        "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY"),
        "XDG_CURRENT_DESKTOP": os.environ.get("XDG_CURRENT_DESKTOP"),
    }


def detect_backend_kind() -> str:
    """Return 'wayland', 'x11' or '' based on the live session."""
    info = detect_session()
    session_type = (info["XDG_SESSION_TYPE"] or "").lower()
    if session_type == "wayland" or info["WAYLAND_DISPLAY"]:
        return "wayland"
    if session_type == "x11" or info["DISPLAY"]:
        return "x11"
    return ""


def create_backend(kind: str = "auto", **kwargs):
    """Instantiate a capture backend. Never silently falls back to mock."""
    from recall.capture.backends.mock import MockCaptureBackend
    from recall.capture.backends.wayland import WaylandPortalBackend
    from recall.capture.backends.x11 import X11CaptureBackend

    resolved = (kind or "auto").lower()
    if resolved == "auto":
        resolved = detect_backend_kind()
        if not resolved:
            raise CaptureBackendUnavailable(
                "cannot detect an X11 or Wayland session "
                "(set XDG_SESSION_TYPE, DISPLAY or WAYLAND_DISPLAY)"
            )
    if resolved == "mock":
        return MockCaptureBackend(**kwargs)
    if resolved == "x11":
        return X11CaptureBackend(**kwargs)
    if resolved == "wayland":
        return WaylandPortalBackend(**kwargs)
    raise CaptureBackendUnavailable(f"unknown capture backend: {kind}")
