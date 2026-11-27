"""Wayland screen capture through XDG Desktop Portal ScreenCast + PipeWire.

Security model: the portal owns consent. This backend never bypasses it, never
takes a screenshot from the compositor directly, and reuses a persistent
ScreenCast session (restore token) so the user is not re-prompted every capture
interval. Global active-window metadata is not available on Wayland, so
``get_active_window`` returns ``None`` instead of guessing.

Requires the optional extra (dbus-next) plus PyGObject/GStreamer with the
PipeWire plugin at runtime.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path

from recall.capture.backend import CaptureBackendUnavailable
from recall.models.snapshot import ScreenFrame, WindowInfo
from recall.utils.paths import state_dir
from recall.utils.timeutil import now_ms

logger = logging.getLogger(__name__)

PORTAL_BUS = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
TOKEN_FILE = state_dir() / "portal_screencast.json"
DIALOG_TIMEOUT = 130.0
FRAME_TIMEOUT_SECONDS = 5.0

# The portal's full introspection XML contains properties with hyphens (e.g.
# "power-saver-enabled"), which dbus-next's validator rejects. Declare only the
# ScreenCast methods we use instead of introspecting the whole object.
_SCREENCAST_NODE_XML = """
<node>
  <interface name="org.freedesktop.portal.ScreenCast">
    <method name="CreateSession">
      <arg type="a{sv}" direction="in"/>
      <arg type="o" direction="out"/>
    </method>
    <method name="SelectSources">
      <arg type="o" direction="in"/>
      <arg type="a{sv}" direction="in"/>
      <arg type="o" direction="out"/>
    </method>
    <method name="Start">
      <arg type="o" direction="in"/>
      <arg type="s" direction="in"/>
      <arg type="a{sv}" direction="in"/>
      <arg type="o" direction="out"/>
    </method>
    <method name="OpenPipeWireRemote">
      <arg type="o" direction="in"/>
      <arg type="a{sv}" direction="in"/>
      <arg type="h" direction="out"/>
    </method>
  </interface>
</node>
"""


def _screencast_proxy(bus):
    from dbus_next.introspection import Node

    node = Node.parse(_SCREENCAST_NODE_XML)
    proxy = bus.get_proxy_object(PORTAL_BUS, PORTAL_PATH, node)
    return proxy.get_interface(SCREENCAST_IFACE)


class PortalError(CaptureBackendUnavailable):
    pass


def _portal_request_path(unique_name: str, token: str) -> str:
    sender = unique_name.lstrip(":").replace(".", "_")
    return f"{PORTAL_PATH}/request/{sender}/{token}"


class WaylandPortalBackend:
    name = "wayland"

    def __init__(self, *, monitors: list[str] | None = None, image_scale: float = 1.0,
                 token_file: Path | None = None, capture_windows: bool = False) -> None:
        self.monitor_filter = monitors or []
        self.image_scale = image_scale
        self.token_file = token_file or TOKEN_FILE
        self.capture_windows = capture_windows
        self._gst = None
        self._pipelines: dict[int, object] = {}
        self._appsinks: dict[int, object] = {}
        self._node_ids: list[int] = []
        self._portal: _PortalSession | None = None
        self._pipewire_fd: int = -1
        self._initialized = False
        self._latest: dict[int, tuple[int, int, bytes, int, str]] = {}
        self._last_sample_mono: float | None = None
        self._frame_ready: dict[int, threading.Event] = {}
        self._frame_lock = threading.Lock()

    # -- portal ----------------------------------------------------------
    def initialize(self) -> None:
        """Ask the portal for (or restore) a ScreenCast session."""
        try:
            import dbus_next  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional extra
            raise CaptureBackendUnavailable(
                "Wayland capture requires the 'wayland' extra (dbus-next): "
                "`uv sync --extra wayland`"
            ) from exc
        try:
            import gi

            gi.require_version("Gst", "1.0")
            from gi.repository import Gst

            Gst.init(None)
            self._gst = Gst
        except Exception as exc:  # pragma: no cover - system dependency
            raise CaptureBackendUnavailable(
                "Wayland capture requires PyGObject + GStreamer with PipeWire "
                f"(gir1.2-gstreamer-1.0, gstreamer1.0-pipewire): {exc}"
            ) from exc

        self._portal = _PortalSession(
            token_file=self.token_file, capture_windows=self.capture_windows
        )
        info = self._portal.start()
        streams = info.get("streams") or []
        if not streams:
            raise PortalError("portal returned no ScreenCast streams")
        self._node_ids = [int(stream["node_id"]) for stream in streams]
        self._pipewire_fd = int(info.get("pipewire_fd", -1))
        if self._pipewire_fd < 0:
            logger.warning("no PipeWire remote fd; screen-cast may be inaccessible")
        self._build_pipelines()
        self._initialized = True
        logger.info(
            "screen-cast session ready: %d stream(s), fd=%s",
            len(self._node_ids), self._pipewire_fd,
        )

    def _build_pipelines(self) -> None:
        Gst = self._gst
        for index, node_id in enumerate(self._node_ids):
            pipeline = Gst.Pipeline.new(f"recall-capture-{index}")
            src = Gst.ElementFactory.make("pipewiresrc", f"src{index}")
            convert = Gst.ElementFactory.make("videoconvert", f"convert{index}")
            sink = Gst.ElementFactory.make("appsink", f"sink{index}")
            if not (src and convert and sink):
                raise CaptureBackendUnavailable(
                    "GStreamer elements pipewiresrc/videoconvert/appsink are required"
                )
            if self._pipewire_fd >= 0:
                src.set_property("fd", self._pipewire_fd)
            src.set_property("path", str(node_id))
            src.set_property("do-timestamp", True)
            sink.set_property("emit-signals", True)
            sink.set_property("max-buffers", 2)
            sink.set_property("drop", True)
            # Force tightly packed RGB; PipeWire may otherwise negotiate BGRx.
            sink.set_property("caps", Gst.Caps.from_string("video/x-raw,format=RGB"))
            sink.connect("new-sample", self._on_new_sample, index)
            self._frame_ready[index] = threading.Event()
            pipeline.add(src)
            pipeline.add(convert)
            pipeline.add(sink)
            src.link(convert)
            convert.link(sink)
            state = pipeline.set_state(Gst.State.PLAYING)
            if state == Gst.StateChangeReturn.FAILURE:  # pragma: no cover
                logger.warning("pipewire pipeline %s failed to start", index)
            self._pipelines[index] = pipeline
            self._appsinks[index] = sink

    # -- capture ---------------------------------------------------------
    def _on_new_sample(self, sink, index: int):
        """Copy the newest frame on the GStreamer streaming thread."""
        Gst = self._gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buffer = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0) if caps is not None else None
        if structure is None:
            return Gst.FlowReturn.OK
        width = int(structure.get_value("width"))
        height = int(structure.get_value("height"))
        ok, mapped = buffer.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            rgb = bytes(mapped.data)
        finally:
            buffer.unmap(mapped)
        pixel_format = "RGB"
        if structure.has_field("format"):
            pixel_format = structure.get_value("format")
        with self._frame_lock:
            self._latest[index] = (width, height, rgb, now_ms(), pixel_format)
            self._last_sample_mono = time.monotonic()
            event = self._frame_ready.get(index)
            if event is not None:
                event.set()
        return Gst.FlowReturn.OK

    def capture(self) -> list[ScreenFrame]:
        if not self._initialized:
            self.initialize()
        frames: list[ScreenFrame] = []
        for index in self._appsinks:
            screen_id = f"m{index}"
            if self.monitor_filter and screen_id not in self.monitor_filter:
                continue
            event = self._frame_ready.get(index)
            if event is not None and not event.is_set():
                event.wait(FRAME_TIMEOUT_SECONDS)
            with self._frame_lock:
                latest = self._latest.get(index)
            if latest is None:
                logger.warning("no PipeWire frame on stream %s yet", screen_id)
                continue
            width, height, raw, ts, pixel_format = latest
            target_w, target_h = width, height
            if self.image_scale < 1.0:
                target_w = max(1, int(width * self.image_scale))
                target_h = max(1, int(height * self.image_scale))
            try:
                rgb = _to_rgb_bytes(raw, width, height, pixel_format)
            except ValueError as exc:
                logger.warning("%s", exc)
                continue
            if (target_w, target_h) != (width, height):
                from PIL import Image

                image = Image.frombytes("RGB", (width, height), rgb)
                image = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
                rgb = image.tobytes()
            frames.append(
                ScreenFrame(
                    screen_id=screen_id,
                    width=target_w,
                    height=target_h,
                    rgb=rgb,
                    timestamp_ms=ts,
                    application=None,
                    window_title=None,
                )
            )
        return frames

    def sample_age_seconds(self) -> float | None:
        """Age of the newest PipeWire frame, or None before the first frame."""
        if self._last_sample_mono is None:
            return None
        return time.monotonic() - self._last_sample_mono

    def get_active_window(self) -> WindowInfo | None:
        """Wayland exposes no global active window; never fabricate metadata."""
        return None

    def reinitialize(self) -> None:
        """Rebuild the capture session (used after suspend or a dead stream)."""
        self.close()
        self.initialize()

    def close(self) -> None:
        for pipeline in self._pipelines.values():
            try:
                pipeline.set_state(self._gst.State.NULL)
            except Exception:  # pragma: no cover
                pass
        self._pipelines.clear()
        self._appsinks.clear()
        if self._portal is not None:
            self._portal.stop()
            self._portal = None
        if self._pipewire_fd >= 0:
            try:
                os.close(self._pipewire_fd)
            except OSError:  # pragma: no cover
                pass
            self._pipewire_fd = -1
        self._latest.clear()
        self._frame_ready.clear()
        self._last_sample_mono = None
        self._initialized = False


# ---------------------------------------------------------------------------
# Persistent portal session (the D-Bus connection must outlive the capture loop,
# otherwise the portal tears the ScreenCast session and PipeWire node down).
# ---------------------------------------------------------------------------
class _PortalSession:
    def __init__(self, *, token_file: Path, capture_windows: bool,
                 timeout: float = DIALOG_TIMEOUT) -> None:
        self._token_file = token_file
        self._capture_windows = capture_windows
        self._timeout = timeout
        self._ready = threading.Event()
        self._result: dict | None = None
        self._error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._run, name="recall-portal", daemon=True)

    def start(self) -> dict:
        self._thread.start()
        if not self._ready.wait(self._timeout):
            self.stop()
            raise PortalError("screen capture permission request timed out")
        if self._error is not None:
            raise PortalError(f"XDG Desktop Portal ScreenCast failed: {self._error}")
        return self._result or {}

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except RuntimeError:  # pragma: no cover - loop already closed
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._main())
        except BaseException as exc:  # noqa: BLE001 - reported to the caller thread
            logger.exception("portal session failed: %r", exc)
            if not self._ready.is_set():
                self._error = exc
                self._ready.set()
            else:  # pragma: no cover - failure after session start
                logger.warning("portal session ended with error: %s", exc)
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    async def _main(self) -> None:
        from dbus_next.aio import MessageBus

        self._stop_event = asyncio.Event()
        bus = await MessageBus(negotiate_unix_fd=True).connect()
        try:
            info = await _portal_flow(
                bus, token_file=self._token_file,
                capture_windows=self._capture_windows,
            )
            self._result = info
            self._ready.set()
            await self._stop_event.wait()
        finally:
            bus.disconnect()


async def _portal_flow(bus, *, token_file: Path, capture_windows: bool) -> dict:
    from dbus_next import Variant

    screencast = _screencast_proxy(bus)
    unique_name = bus.unique_name

    restore_token = _load_restore_token(token_file)
    token = f"recall{int(__import__('time').time() * 1000) % 10**9}"
    handle_token = f"t{token}"
    options = {
        "handle_token": Variant("s", handle_token),
        "session_handle_token": Variant("s", f"s{token}"),
    }
    create_results = await _call_with_response(
        bus, unique_name, handle_token,
        lambda: screencast.call_create_session(options),
    )
    session_handle = _variant_str(create_results.get("session_handle"))
    if not session_handle:
        raise PortalError("portal did not return a ScreenCast session handle")

    select_options = {
        "types": Variant("u", 1 | (2 if capture_windows else 0)),
        "multiple": Variant("b", True),
        "cursor_mode": Variant("u", 1),
        # Ask the portal to persist the selection; the returned restore token
        # lets a resumed/restarted daemon reopen the stream without a new dialog.
        "persist_mode": Variant("u", 2),
    }
    if restore_token:
        select_options["restore_token"] = Variant("s", restore_token)
    handle_token = f"t{token}s"
    select_options["handle_token"] = Variant("s", handle_token)
    await _call_with_response(
        bus, unique_name, handle_token,
        lambda: screencast.call_select_sources(session_handle, select_options),
    )

    handle_token = f"t{token}start"
    start_options = {"handle_token": Variant("s", handle_token)}
    results = await _call_with_response(
        bus, unique_name, handle_token,
        lambda: screencast.call_start(session_handle, "", start_options),
    )
    streams = []
    for stream in _unwrap(results.get("streams")) or []:
        node_id, props = stream[0], _unwrap(stream[1]) or {}
        entry = {"node_id": int(node_id)}
        size = props.get("size")
        if size is not None:
            entry["width"], entry["height"] = [int(v) for v in size]
        streams.append(entry)
    new_token = _unwrap(results.get("restore_token"))
    if new_token:
        _save_restore_token(token_file, str(new_token))
    pipewire_fd = -1
    try:
        # dbus-next replaces the 'h' index with the actual received fd.
        pipewire_fd = int(await screencast.call_open_pipe_wire_remote(session_handle, {}))
        logger.info("opened PipeWire remote fd %s", pipewire_fd)
    except Exception as exc:  # pragma: no cover - portal version differences
        logger.warning("OpenPipeWireRemote failed: %s", exc)
    return {"session_handle": session_handle, "streams": streams,
            "pipewire_fd": pipewire_fd}


def _unwrap(value):
    from dbus_next import Variant

    if isinstance(value, Variant):
        return _unwrap(value.value)
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unwrap(item) for item in value]
    return value


def _variant_str(value) -> str | None:
    if value is None:
        return None
    raw = getattr(value, "value", value)
    return str(raw) if raw else None


async def _call_with_response(bus, unique_name: str, handle_token: str, call):
    """Invoke a portal call and await its Request.Response signal."""
    from dbus_next import Message

    request_path = _portal_request_path(unique_name, handle_token)
    future = asyncio.get_running_loop().create_future()

    def handler(message: Message) -> bool:
        path = message.path or ""
        if path != request_path:
            return False
        if message.member != "Response" or message.interface != "org.freedesktop.portal.Request":
            return False
        body = message.body
        code, results = int(body[0]), dict(body[1] or {})
        if not future.done():
            if code != 0:
                future.set_exception(
                    PortalError(f"user denied or portal failed (response code {code})")
                )
            else:
                future.set_result((path, results))
        return True

    bus.add_message_handler(handler)
    try:
        await call()
        _, results = await asyncio.wait_for(future, timeout=100)
        return results
    finally:
        try:
            bus.remove_message_handler(handler)
        except Exception:  # pragma: no cover
            pass


def _load_restore_token(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("restore_token")
    except (OSError, ValueError):
        return None


def _save_restore_token(path: Path, token: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"restore_token": token}), encoding="utf-8")
        path.chmod(0o600)
    except OSError:  # pragma: no cover
        logger.warning("could not persist portal restore token")


def _to_rgb_bytes(raw: bytes, width: int, height: int, pixel_format: str) -> bytes:
    """Normalize a GStreamer frame to tightly packed RGB888."""
    expected = width * height * 3
    if pixel_format in ("RGB", "BGR") and len(raw) == expected:
        if pixel_format == "RGB":
            return raw
        from PIL import Image

        return Image.frombytes("RGB", (width, height), raw, "raw", "BGR").tobytes()
    if len(raw) in (width * height * 4, width * height * 3):
        from PIL import Image

        mode = "RGBA" if pixel_format in ("RGBA", "BGRA", "ARGB", "ABGR") else "RGB"
        raw_mode = "BGRA" if pixel_format.startswith("BGRA") else "BGRX"
        if pixel_format in ("RGBA", "BGRA", "ARGB", "ABGR"):
            raw_mode = "BGRA" if pixel_format == "BGRA" else "RGBA"
        image = Image.frombytes(mode if mode == "RGBA" else "RGB", (width, height),
                                raw, "raw", raw_mode)
        return image.convert("RGB").tobytes()
    raise ValueError(
        f"unexpected frame buffer {len(raw)} bytes for {width}x{height} "
        f"format {pixel_format}"
    )
