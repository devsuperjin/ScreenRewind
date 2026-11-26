"""Small reusable widgets and formatting helpers for the Recall UI."""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from recall.ui.async_bridge import AsyncBridge

logger = logging.getLogger(__name__)

ThumbnailCallback = Callable[[QPixmap | None], None]


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------
def format_timestamp(timestamp_ms: int, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Render an epoch-millisecond timestamp in the user's local time zone."""
    try:
        return datetime.fromtimestamp(int(timestamp_ms) / 1000.0).strftime(fmt)
    except (OSError, OverflowError, ValueError, TypeError):
        return "unknown time"


def similarity_text(similarity: float) -> str:
    """Format cosine similarity (0..1) for display; never expose distance."""
    try:
        value = max(0.0, min(1.0, float(similarity)))
    except (TypeError, ValueError):
        value = 0.0
    return f"{value * 100:.0f}% similarity"


def shorten_text(text: str | None, limit: int = 220) -> str:
    normalized = " ".join((text or "").split())
    if not normalized:
        return ""
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 1)].rstrip() + "…"


def application_text(application: str | None) -> str:
    return application.strip() if application and application.strip() else "Unknown application"


def window_text(title: str | None) -> str:
    return title.strip() if title and title.strip() else "Untitled window"


def format_bytes(size: int | float) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def set_dynamic_property(widget: QWidget, name: str, value: object) -> None:
    """Set a Qt property used by the stylesheet and force a repolish."""
    widget.setProperty(name, value)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)


# ---------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------
class ImageLoader(QObject):
    """Load thumbnails/screenshots off the GUI thread and cache scaled pixmaps."""

    def __init__(
        self,
        bridge: AsyncBridge,
        data_root: Path,
        parent: QObject | None = None,
        *,
        max_cache: int = 120,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._data_root = Path(data_root)
        self._cache: "OrderedDict[tuple[str, int, int], QPixmap]" = OrderedDict()
        self._max_cache = max_cache

    def set_root(self, root: Path | str) -> None:
        root = Path(root)
        if root != self._data_root:
            self._data_root = root
            self._cache.clear()

    def load(
        self,
        relative_path: str | None,
        callback: ThumbnailCallback,
        *,
        size: QSize | None = None,
    ) -> None:
        if not relative_path:
            self._deliver_later(callback, None)
            return
        path = Path(relative_path)
        if not path.is_absolute():
            path = self._data_root / path
        width = size.width() if size is not None else 0
        height = size.height() if size is not None else 0
        key = (str(path), width, height)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self._deliver_later(callback, cached)
            return

        def receive(image: object) -> None:
            if not isinstance(image, QImage) or image.isNull():
                self._invoke(callback, None)
                return
            pixmap = QPixmap.fromImage(image)
            if size is not None and not size.isEmpty():
                pixmap = pixmap.scaled(
                    size, Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            self._cache[key] = pixmap
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)
            self._invoke(callback, pixmap)

        def failed(error: BaseException) -> None:
            logger.warning("cannot load image %s: %s", path, error)
            self._invoke(callback, None)

        try:
            self._bridge.submit_blocking(
                lambda: self._read(path),
                on_result=receive,
                on_error=failed,
                label=f"image {path.name}",
            )
        except RuntimeError:
            logger.debug("image loader submitted after shutdown")
            self._deliver_later(callback, None)

    def _deliver_later(self, callback: ThumbnailCallback, pixmap: QPixmap | None) -> None:
        QTimer.singleShot(0, lambda: self._invoke(callback, pixmap))

    def _invoke(self, callback: ThumbnailCallback, pixmap: QPixmap | None) -> None:
        try:
            callback(pixmap)
        except RuntimeError:  # widget was deleted between request and delivery
            logger.debug("image callback target no longer exists")
        except Exception:  # pragma: no cover - callback bug
            logger.exception("image callback failed")

    @staticmethod
    def _read(path: Path) -> QImage:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            raise OSError(reader.errorString() or "unreadable image")
        return image


# ---------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------
class StatePanel(QWidget):
    """Centered empty/loading/error message with an optional action button."""

    action_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatePanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 44, 28, 44)
        layout.setSpacing(9)
        layout.addStretch(1)
        self.title = QLabel()
        self.title.setObjectName("StateTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        self.body = QLabel()
        self.body.setObjectName("StateBody")
        self.body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.body.setWordWrap(True)
        self.body.setMaximumWidth(620)
        self.action = QPushButton()
        self.action.setProperty("primary", True)
        self.action.clicked.connect(self.action_clicked)
        self.action.hide()
        layout.addWidget(self.title, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.body, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.action, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)
        self.hide()

    def show_message(
        self,
        title: str,
        body: str = "",
        *,
        action: str | None = None,
        severity: str = "muted",
    ) -> None:
        self.title.setText(title)
        self.body.setText(body)
        self.body.setVisible(bool(body))
        set_dynamic_property(self.body, "severity", severity)
        if action:
            self.action.setText(action)
            self.action.show()
        else:
            self.action.hide()
        self.show()


class PageHeader(QWidget):
    """Consistent page title plus one-line subtitle."""

    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("PageTitle")
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("PageSubtitle")
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        layout.addWidget(self.title_label)
        layout.addWidget(self.subtitle_label)

    def set_subtitle(self, text: str) -> None:
        self.subtitle_label.setText(text)
        self.subtitle_label.setVisible(bool(text))
