"""Deterministic mock backend for CI, tests and headless demos."""

from __future__ import annotations

import io
import time
from pathlib import Path

from PIL import Image, ImageDraw

from recall.models.snapshot import ScreenFrame, WindowInfo
from recall.utils.timeutil import now_ms


class MockCaptureBackend:
    """Renders synthetic "screens" with text so OCR and retrieval can be tested.

    Frames can be loaded from image files (``fixtures``) or synthesised from
    ``titles``; the content changes on every capture unless ``static`` is set.
    """

    name = "mock"

    def __init__(self, *, width: int = 1280, height: int = 720, monitor_count: int = 1,
                 fixtures: list[str | Path] | None = None, titles: list[str] | None = None,
                 static: bool = False, app: str = "MockTerminal",
                 image_scale: float = 1.0, monitors: list[str] | None = None,
                 **_: object) -> None:
        self.scale = max(0.05, min(1.0, image_scale))
        self.width = max(64, int(width * self.scale))
        self.height = max(48, int(height * self.scale))
        if isinstance(monitors, int):  # backward-compatible positional count
            monitor_count, monitors = monitors, None
        self.monitor_filter = monitors or []
        self.monitors = max(1, len(monitors) if monitors else monitor_count)
        self.fixtures = [Path(f) for f in (fixtures or [])]
        self.titles = titles or ["Mock window"]
        self.static = static
        self.app = app
        self._initialized = False
        self._counter = 0

    def initialize(self) -> None:
        for fixture in self.fixtures:
            if not fixture.exists():
                raise FileNotFoundError(f"mock fixture missing: {fixture}")
        self._initialized = True

    def _render(self, index: int) -> Image.Image:
        if self.fixtures:
            fixture = self.fixtures[index % len(self.fixtures)]
            with Image.open(fixture) as image:
                return image.convert("RGB").resize((self.width, self.height))
        palette = [(24, 24, 28), (210, 225, 240), (26, 60, 34), (64, 24, 70)]
        background = palette[index % len(palette)]
        foreground = (20, 20, 20) if sum(background) > 360 else (235, 235, 235)
        image = Image.new("RGB", (self.width, self.height), background)
        draw = ImageDraw.Draw(image)
        title = self.titles[index % len(self.titles)]
        draw.rectangle([40, 40, self.width - 40, 90], fill=foreground)
        draw.text((60, 55), f"{self.app} — {title}",
                  fill=background if sum(foreground) > 300 else (240, 240, 240))
        # Large, strongly varying shape so perceptual hashes differ per frame.
        offset = (index * 97) % max(1, self.width - 200)
        draw.rectangle([offset, self.height - 160, offset + 180, self.height - 40],
                       fill=foreground)
        lines = [
            "$ systemctl status jenkins",
            "jenkins.service - Jenkins Continuous Integration Server",
            "Active: failed (Result: exit-code)",
            "jenkins[4211]: ERROR: GPU initialization error code 0x1F",
            "jenkins[4211]: HIP error: no ROCm-capable device found",
            f"frame={index} time={now_ms() if not self.static else 0}",
        ]
        for i, line in enumerate(lines):
            draw.text((60, 140 + i * 34), line, fill=foreground)
        return image

    def capture(self) -> list[ScreenFrame]:
        if not self._initialized:
            self.initialize()
        ts = now_ms()
        index = 0 if self.static else self._counter
        self._counter += 1
        base = self._render(index)
        frames: list[ScreenFrame] = []
        for monitor in range(self.monitors):
            image = base.copy() if monitor == 0 else base.rotate(0)
            if monitor:
                draw = ImageDraw.Draw(image)
                draw.text((60, self.height - 60), f"monitor {monitor + 1}",
                          fill=(180, 180, 180))
            frames.append(
                ScreenFrame(
                    screen_id=f"mock-m{monitor}",
                    width=image.width,
                    height=image.height,
                    rgb=image.tobytes(),
                    timestamp_ms=ts + monitor,
                    application=self.app,
                    window_title=self.titles[index % len(self.titles)],
                )
            )
        return frames

    def get_active_window(self) -> WindowInfo | None:
        return WindowInfo(application=self.app, window_title=self.titles[0], pid=None)

    def reinitialize(self) -> None:
        """Rebuild the capture session (used after suspend or a dead stream)."""
        self.close()
        self.initialize()

    def close(self) -> None:
        self._initialized = False


class StaticImageBackend(MockCaptureBackend):
    """Mock backend always returning the same rendered frame."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("static", True)
        super().__init__(**kwargs)
