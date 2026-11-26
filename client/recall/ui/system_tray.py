"""Optional system tray integration with graceful no-tray fallback."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QRect, Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

if TYPE_CHECKING:  # pragma: no cover - type checking only
    from recall.ui.main_window import MainWindow

logger = logging.getLogger(__name__)


def app_icon() -> QIcon:
    """Generate a small branded icon without shipping binary assets."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#4f7cff"))
    painter.drawRoundedRect(QRect(2, 2, 60, 60), 16, 16)
    font = QFont()
    font.setPixelSize(38)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor("#ffffff"))
    painter.drawText(QRect(0, 0, 64, 64), Qt.AlignmentFlag.AlignCenter, "R")
    painter.end()
    return QIcon(pixmap)


class SystemTray(QObject):
    """Thin QSystemTrayIcon wrapper delegating actions to the main window."""

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._window = window
        self._service_running = False
        self._paused = False
        self._pending = 0

        self._status_action = QAction("Status: Offline", self)
        self._status_action.setEnabled(False)

        self._open_action = QAction("Open Recall", self)
        self._open_action.triggered.connect(window.open_from_tray)

        self._pause_action = QAction("Pause capture", self)
        self._pause_action.triggered.connect(window.toggle_capture)

        self._capture_action = QAction("Capture Now", self)
        self._capture_action.triggered.connect(window.capture_now)

        self._start_action = QAction("Start Background Service", self)
        self._start_action.triggered.connect(window.start_service)

        self._stop_action = QAction("Stop Background Service", self)
        self._stop_action.triggered.connect(window.stop_service)

        self._quit_action = QAction("Quit", self)
        self._quit_action.triggered.connect(window.quit_application)

        menu = QMenu(window)
        menu.addAction(self._status_action)
        menu.addSeparator()
        menu.addAction(self._open_action)
        menu.addAction(self._pause_action)
        menu.addAction(self._capture_action)
        menu.addSeparator()
        menu.addAction(self._start_action)
        menu.addAction(self._stop_action)
        menu.addSeparator()
        menu.addAction(self._quit_action)
        self._menu = menu

        self._tray = QSystemTrayIcon(app_icon(), self)
        self._tray.setToolTip("Recall")
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_activated)
        self._tray.show()
        self.set_state(service_running=False, paused=False, pending=0)

    # -- state -----------------------------------------------------------
    def set_state(self, *, service_running: bool, paused: bool, pending: int) -> None:
        self._service_running = service_running
        self._paused = paused
        self._pending = max(0, int(pending))
        if service_running:
            state = "Paused" if paused else "Running"
        else:
            state = "Offline"
        pending_suffix = f" · Pending {self._pending}"
        self._status_action.setText(f"Status: {state}{pending_suffix}")
        self._tray.setToolTip(f"Recall — {state}{pending_suffix}")
        self._pause_action.setText("Resume capture" if paused else "Pause capture")
        self._pause_action.setEnabled(service_running)
        self._capture_action.setEnabled(service_running)
        self._start_action.setEnabled(not service_running)
        self._stop_action.setEnabled(service_running)

    def dispose(self) -> None:
        try:
            self._tray.hide()
            self._tray.setContextMenu(None)
        except Exception:  # pragma: no cover - desktop dependent
            logger.debug("tray cleanup failed", exc_info=True)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._window.open_from_tray()


def create_tray(window: "MainWindow") -> SystemTray | None:
    """Create a tray icon, or return ``None`` when the desktop has no tray."""
    try:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.info("system tray is not available; running without one")
            return None
        return SystemTray(window)
    except Exception:  # pragma: no cover - desktop dependent
        logger.exception("could not create the system tray icon")
        return None
