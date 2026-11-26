"""Real-desktop capture tests. These are NOT run in normal CI.

They require an X11 or Wayland session. The Wayland test additionally needs an
interactive portal consent dialog, which only runs when RECALL_TEST_PORTAL=1.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.desktop_required


def test_x11_backend_captures_frames():
    if not os.environ.get("DISPLAY"):
        pytest.skip("no DISPLAY in this environment")
    from recall.capture.backend import create_backend

    backend = create_backend("x11")
    backend.initialize()
    try:
        frames = backend.capture()
        window = backend.get_active_window()
    finally:
        backend.close()
    assert frames, "X11 backend returned no frames"
    frame = frames[0]
    assert frame.width > 0 and frame.height > 0
    assert len(frame.rgb) == frame.width * frame.height * 3
    # Under a native Wayland session XWayland can only see its own root window,
    # which is black; that is a session limitation, not a capture failure.
    if window is not None:
        assert window.window_title is None or isinstance(window.window_title, str)


def test_wayland_portal_backend_requires_explicit_consent():
    if not os.environ.get("WAYLAND_DISPLAY"):
        pytest.skip("no Wayland session")
    pytest.importorskip("dbus_next", reason="install the 'wayland' extra")
    if os.environ.get("RECALL_TEST_PORTAL") != "1":
        pytest.skip("interactive ScreenCast consent not enabled (set RECALL_TEST_PORTAL=1)")
    from recall.capture.backends.wayland import WaylandPortalBackend

    backend = WaylandPortalBackend()
    backend.initialize()
    try:
        frames = backend.capture()
        assert backend.get_active_window() is None  # never fabricated
    finally:
        backend.close()
    assert frames, "portal backend returned no frames"
