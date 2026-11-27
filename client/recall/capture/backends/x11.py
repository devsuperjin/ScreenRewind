"""X11 capture backend: MSS framebuffer + EWMH active window metadata."""

from __future__ import annotations

import logging

from recall.capture.backend import CaptureBackendUnavailable
from recall.models.snapshot import ScreenFrame, WindowInfo
from recall.utils.timeutil import now_ms

logger = logging.getLogger(__name__)


class X11CaptureBackend:
    name = "x11"

    def __init__(self, *, monitors: list[str] | None = None, image_scale: float = 1.0) -> None:
        self.monitor_filter = monitors or []
        self.image_scale = image_scale
        self._sct = None
        self._xlib = None
        self._display = None
        self._root = None

    # -- lifecycle -------------------------------------------------------
    def initialize(self) -> None:
        import mss

        try:
            self._sct = mss.mss()
        except Exception as exc:  # pragma: no cover - environment specific
            raise CaptureBackendUnavailable(f"cannot open X11 display: {exc}") from exc
        try:
            self._init_ewmh()
        except Exception as exc:  # pragma: no cover - optional metadata
            logger.warning("EWMH metadata unavailable: %s", exc)
            self._xlib = None
        if not self.monitor_filter:
            count = max(0, len(self._sct.monitors) - 1)
            self.monitor_filter = [f"m{i}" for i in range(count)]

    def _init_ewmh(self) -> None:
        from Xlib import display
        from Xlib import X

        self._xlib = X
        self._display = display.Display()
        self._root = self._display.screen().root
        self._atom_active = self._display.intern_atom("_NET_ACTIVE_WINDOW")
        self._atom_name = self._display.intern_atom("_NET_WM_NAME")
        self._atom_utf8 = self._display.intern_atom("UTF8_STRING")
        self._atom_pid = self._display.intern_atom("_NET_WM_PID")

    # -- capture ---------------------------------------------------------
    def capture(self) -> list[ScreenFrame]:
        if self._sct is None:
            self.initialize()
        window = self.get_active_window()
        ts = now_ms()
        frames: list[ScreenFrame] = []
        for index, monitor in enumerate(self._sct.monitors[1:], start=1):
            screen_id = f"m{index - 1}"
            if self.monitor_filter and screen_id not in self.monitor_filter:
                continue
            try:
                shot = self._sct.grab(monitor)
            except Exception as exc:  # pragma: no cover - compositor specific
                logger.warning("monitor %s capture failed: %s", screen_id, exc)
                continue
            width, height = shot.width, shot.height
            if self.image_scale < 1.0:
                width = max(1, int(width * self.image_scale))
                height = max(1, int(height * self.image_scale))
            image = self._to_rgb(shot, width, height)
            frames.append(
                ScreenFrame(
                    screen_id=screen_id,
                    width=width,
                    height=height,
                    rgb=image,
                    timestamp_ms=ts,
                    application=window.application if window else None,
                    window_title=window.window_title if window else None,
                )
            )
        return frames

    @staticmethod
    def _to_rgb(shot, width: int, height: int) -> bytes:
        from PIL import Image

        image = Image.frombytes("RGB", (shot.width, shot.height), shot.bgra, "raw", "BGRX")
        if (width, height) != (shot.width, shot.height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        return image.tobytes()

    # -- metadata --------------------------------------------------------
    def get_active_window(self) -> WindowInfo | None:
        if self._display is None:
            return None
        try:
            prop = self._root.get_full_property(self._atom_active, self._xlib.AnyPropertyType)
            if prop is None or not prop.value:
                return None
            window = self._display.create_resource_object("window", int(prop.value[0]))
            if not window:
                return None
            title = self._read_text(window, self._atom_name) or self._read_text(
                window, self._xlib.XA_WM_NAME
            )
            pid = None
            pid_prop = window.get_full_property(self._atom_pid, self._xlib.AnyPropertyType)
            if pid_prop is not None and pid_prop.value:
                pid = int(pid_prop.value[0])
            app = self._app_name(window) or (self._app_from_pid(pid) if pid else None)
            return WindowInfo(application=app, window_title=title, pid=pid)
        except Exception:  # pragma: no cover - race with closing windows
            return None

    def _read_text(self, window, atom) -> str | None:
        try:
            prop = window.get_full_property(atom, self._xlib.AnyPropertyType)
            if prop is None or prop.value is None:
                return None
            value = prop.value
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace").strip() or None
            return str(value).strip() or None
        except Exception:  # pragma: no cover
            return None

    def _app_name(self, window) -> str | None:
        try:
            cls = window.get_wm_class()
            if cls:
                return cls[-1]
        except Exception:  # pragma: no cover
            pass
        return None

    @staticmethod
    def _app_from_pid(pid: int) -> str | None:
        try:
            return open(f"/proc/{pid}/comm", encoding="utf-8").read().strip() or None
        except OSError:
            return None

    def reinitialize(self) -> None:
        """Rebuild the capture session (used after suspend or a dead stream)."""
        self.close()
        self.initialize()

    def close(self) -> None:
        if self._display is not None:
            try:
                self._display.close()
            except Exception:  # pragma: no cover
                pass
            self._display = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:  # pragma: no cover
                pass
            self._sct = None
