"""Main window: sidebar navigation, service status, actions and page hosting."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from recall import __version__
from recall.config import AppConfig
from recall.ui.async_bridge import AsyncBridge
from recall.ui.backend import Backend
from recall.ui.search_page import SearchPage
from recall.ui.settings_page import SettingsPage
from recall.ui.system_tray import app_icon
from recall.ui.timeline_page import TimelinePage
from recall.ui.widgets import ImageLoader, format_bytes

if TYPE_CHECKING:  # pragma: no cover - type checking only
    from recall.ui.system_tray import SystemTray

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Top-level Recall window shared by the CLI ``recall ui`` entry point."""

    def __init__(
        self,
        config: AppConfig,
        config_path: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._config_path = config_path
        self._backend = Backend(config, config_path)
        self._bridge = AsyncBridge(self)
        self._bridge.unhandled_error.connect(self._on_unhandled_error)
        self._image_loader = ImageLoader(
            self._bridge, config.data_path(), self
        )
        self._tray: "SystemTray | None" = None

        self._bootstrap_done = False
        self._pages_activated = False
        self._shutdown_done = False
        self._status_busy = False
        self._embedding_busy = False
        self._service_busy = False
        self._action_busy = False
        self._service_running = False
        self._paused = False
        self._consent_granted = False
        self._last_status: dict = {}
        self._pending = 0
        self._mode: str | None = None
        self._embedding_state = "unknown"
        self._status_error: str | None = None
        self._banner_mode = "start"

        self.setWindowTitle("Recall — local semantic memory")
        self.setWindowIcon(app_icon())
        self.resize(1220, 820)
        self.setMinimumSize(980, 640)
        self._build_ui()
        self._build_actions()
        self._update_controls()

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(5000)
        self._status_timer.timeout.connect(self._refresh_status_now)
        self._embedding_timer = QTimer(self)
        self._embedding_timer.setInterval(180_000)
        self._embedding_timer.timeout.connect(self._check_embedding)

        self._bridge.start()
        self._start_backend()

    # -- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("Page")
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_sidebar())

        right = QWidget()
        right.setObjectName("Page")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(14, 12, 14, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self._build_record_bar())
        right_layout.addWidget(self._build_banner())

        self._stack = QStackedWidget()
        self._stack.setObjectName("Content")
        self.search_page = SearchPage(
            self._backend,
            self._bridge,
            self._image_loader,
            default_top_k=self._config.retrieval.top_k,
            parent=self._stack,
        )
        self.timeline_page = TimelinePage(
            self._backend, self._bridge, self._image_loader, parent=self._stack
        )
        self.settings_page = SettingsPage(
            self._config,
            self._config_path,
            self._backend,
            self._bridge,
            parent=self._stack,
        )
        self.settings_page.consent_changed.connect(self._on_consent_changed)
        self.settings_page.embedding_checked.connect(self._on_embedding_checked)
        self.search_page.embedding_offline.connect(self._on_embedding_offline)
        for page in (self.search_page, self.timeline_page, self.settings_page):
            self._stack.addWidget(page)
        self._nav.setCurrentRow(0)
        right_layout.addWidget(self._stack, 1)
        layout.addWidget(right, 1)
        self.setCentralWidget(central)

        status = self.statusBar()
        status.setSizeGripEnabled(True)
        self._service_label = QLabel("Service: connecting…")
        self._capture_label = QLabel("Capture: unknown")
        self._backend_label = QLabel("Backend: —")
        self._pending_label = QLabel("Pending: 0")
        self._embedding_label = QLabel("Embedding: unknown")
        status.addWidget(self._service_label)
        status.addWidget(self._capture_label)
        status.addWidget(self._backend_label)
        status.addPermanentWidget(self._pending_label)
        status.addPermanentWidget(self._embedding_label)

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(236)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 20, 14, 14)
        layout.setSpacing(8)

        title = QLabel("Recall")
        title.setObjectName("AppTitle")
        subtitle = QLabel("local semantic memory")
        subtitle.setObjectName("AppSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(16)

        self._nav = QListWidget()
        self._nav.setObjectName("Nav")
        self._nav.setFrameShape(QFrame.Shape.NoFrame)
        self._nav.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        nav_items = (
            ("Search", QStyle.StandardPixmap.SP_FileDialogContentsView),
            ("Timeline", QStyle.StandardPixmap.SP_FileDialogListView),
            ("Settings", QStyle.StandardPixmap.SP_FileDialogDetailedView),
        )
        for text, icon_type in nav_items:
            item = QListWidgetItem(self.style().standardIcon(icon_type), text)
            item.setSizeHint(QSize(0, 42))
            self._nav.addItem(item)
        self._nav.currentRowChanged.connect(self._on_nav_changed)
        layout.addWidget(self._nav, 1)

        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Plain)
        layout.addWidget(separator)

        self._pause_button = QPushButton("Pause capture")
        self._pause_button.setProperty("flat", True)
        self._pause_button.clicked.connect(self.toggle_capture)
        self._capture_button = QPushButton("Capture now")
        self._capture_button.setProperty("flat", True)
        self._capture_button.clicked.connect(self.capture_now)
        layout.addWidget(self._pause_button)
        layout.addWidget(self._capture_button)

        self._storage_label = QLabel("No local data yet")
        self._storage_label.setProperty("muted", True)
        self._storage_label.setWordWrap(True)
        self._storage_label.setContentsMargins(4, 8, 4, 0)
        layout.addWidget(self._storage_label)
        version = QLabel(f"v{__version__}")
        version.setProperty("muted", True)
        version.setContentsMargins(4, 0, 4, 0)
        layout.addWidget(version)

        return sidebar

    def _build_record_bar(self) -> QWidget:
        """Prominent recording control: the primary way to start/stop capture."""
        bar = QFrame()
        bar.setObjectName("RecordBar")
        bar.setStyleSheet(
            "QFrame#RecordBar { background: rgba(127,127,127,0.08);"
            " border: 1px solid rgba(127,127,127,0.20); border-radius: 8px; }"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 8, 10, 8)
        layout.setSpacing(10)
        self._record_dot = QLabel("●")
        self._record_dot.setStyleSheet("font-size: 16px; color: #999;")
        self._record_title = QLabel("Screen recording")
        self._record_title.setStyleSheet("font-weight: 600;")
        self._record_detail = QLabel("")
        self._record_detail.setProperty("muted", True)
        self._record_button = QPushButton("Start recording")
        self._record_button.setMinimumWidth(150)
        self._record_button.clicked.connect(self.toggle_capture)
        layout.addWidget(self._record_dot)
        layout.addWidget(self._record_title)
        layout.addWidget(self._record_detail)
        layout.addStretch(1)
        layout.addWidget(self._record_button)
        return bar

    def _update_record_bar(self, *, running: bool, capture_enabled: bool,
                           interval: float, backend: str,
                           backend_state: str = "ready",
                           last_capture_ms: int | None = None) -> None:
        consent = self._consent_granted
        if running and backend_state == "starting":
            self._record_dot.setStyleSheet("font-size: 16px; color: #d9a13b;")
            self._record_detail.setText("waiting for screen-share permission…")
            self._record_button.setText("Waiting…")
            self._record_button.setStyleSheet(
                "QPushButton { border: none; border-radius: 6px; padding: 6px 14px;"
                " font-weight: 600; background: #555; color: #ddd; }"
            )
            self._record_button.setEnabled(False)
            return
        if running and backend_state == "unavailable":
            self._record_dot.setStyleSheet("font-size: 16px; color: #e5484d;")
            self._record_detail.setText("capture backend unavailable")
            self._record_button.setText("Service settings")
            self._record_button.setStyleSheet(
                "QPushButton { border: none; border-radius: 6px; padding: 6px 14px;"
                " font-weight: 600; background: #666; color: white; }"
            )
            self._record_button.setEnabled(True)
            return
        if not running:
            dot, detail, button = "#999", "service offline", "Start service"
            button_style = "background: #3574d4; color: white;"
        elif not consent:
            dot, detail, button = "#d9a13b", "consent required", "Grant consent"
            button_style = "background: #d9a13b; color: #1b1b1b;"
        elif not capture_enabled:
            dot, detail, button = "#999", "disabled in settings", "Open settings"
            button_style = "background: #666; color: white;"
        elif self._paused:
            dot, detail, button = "#999", "paused — nothing is saved", "Start recording"
            button_style = "background: #2f9e63; color: white;"
        else:
            dot = "#e5484d"
            detail = f"every {interval:g}s · {backend}"
            if last_capture_ms:
                import datetime
                stamp = datetime.datetime.fromtimestamp(last_capture_ms / 1000).strftime("%H:%M:%S")
                detail += f" · last {stamp}"
            button = "Stop recording"
            button_style = "background: #e5484d; color: white;"
        self._record_dot.setStyleSheet(f"font-size: 16px; color: {dot};")
        self._record_detail.setText(detail)
        self._record_button.setText(button)
        self._record_button.setStyleSheet(
            "QPushButton { border: none; border-radius: 6px; padding: 6px 14px;"
            f" font-weight: 600; {button_style} }}"
        )
        self._record_button.setEnabled(
            not (self._service_busy or self._action_busy)
        )

    def _build_banner(self) -> QWidget:
        self._banner = QFrame()
        self._banner.setObjectName("Banner")
        self._banner.setVisible(False)
        layout = QHBoxLayout(self._banner)
        layout.setContentsMargins(14, 10, 12, 10)
        layout.setSpacing(14)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        self._banner_title = QLabel("Background service is offline")
        self._banner_title.setObjectName("BannerTitle")
        self._banner_body = QLabel(
            "Showing local data in read-only mode. Capture, deletion, consent and "
            "manual capture require the background service."
        )
        self._banner_body.setObjectName("BannerBody")
        self._banner_body.setWordWrap(True)
        text_layout.addWidget(self._banner_title)
        text_layout.addWidget(self._banner_body)
        layout.addLayout(text_layout, 1)
        self._banner_button = QPushButton("Start service")
        self._banner_button.setProperty("primary", True)
        self._banner_button.clicked.connect(self._banner_action)
        layout.addWidget(self._banner_button, 0, Qt.AlignmentFlag.AlignVCenter)
        return self._banner

    def _build_actions(self) -> None:
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.quit_application)
        file_menu.addAction(quit_action)

        view_menu = menu.addMenu("&View")
        for index, (text, shortcut) in enumerate(
            (("Search", "Ctrl+1"), ("Timeline", "Ctrl+2"), ("Settings", "Ctrl+3"))
        ):
            action = QAction(text, self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda _checked=False, row=index: self._select_page(row))
            view_menu.addAction(action)

        service_menu = menu.addMenu("&Service")
        self._start_action = QAction("Start Background Service", self)
        self._start_action.triggered.connect(self.start_service)
        service_menu.addAction(self._start_action)
        self._stop_action = QAction("Stop Background Service", self)
        self._stop_action.triggered.connect(self.stop_service)
        service_menu.addAction(self._stop_action)
        service_menu.addSeparator()
        self._pause_action = QAction("Pause capture", self)
        self._pause_action.triggered.connect(self.toggle_capture)
        service_menu.addAction(self._pause_action)
        self._capture_action = QAction("Capture Now", self)
        self._capture_action.triggered.connect(self.capture_now)
        service_menu.addAction(self._capture_action)

    # -- navigation ------------------------------------------------------
    def _on_nav_changed(self, row: int) -> None:
        if 0 <= row < self._stack.count():
            self._stack.setCurrentIndex(row)

    def _select_page(self, row: int) -> None:
        self._nav.setCurrentRow(row)

    # -- backend bootstrap ----------------------------------------------
    def _start_backend(self) -> None:
        if self._shutdown_done:
            return
        self._status_error = None
        self._show_banner(
            "Connecting to Recall…",
            "Checking for a running background service and opening local data.",
            action=None,
        )
        self._bridge.submit_coro(
            self._backend.initialize,
            on_result=self._on_backend_ready,
            on_error=self._on_backend_error,
            label="connect backend",
        )

    def _on_backend_ready(self, status: dict) -> None:
        if self._shutdown_done:
            return
        self._bootstrap_done = True
        self._apply_status(status)
        if not self._pages_activated:
            self.search_page.activate()
            self.timeline_page.activate()
            self.settings_page.activate()
            self._pages_activated = True
        self._status_timer.start()
        self._embedding_timer.start()
        QTimer.singleShot(700, self._check_embedding)

    def _on_backend_error(self, error: BaseException) -> None:
        if self._shutdown_done:
            return
        logger.error("backend initialization failed: %s", error)
        self._bootstrap_done = False
        self._service_label.setText("Service: unavailable")
        self._capture_label.setText("Capture: unavailable")
        self._show_banner(
            "Recall backend unavailable",
            f"{type(error).__name__}: {error}",
            action="Retry",
            mode="backend",
        )

    def _on_unhandled_error(self, label: str, message: str) -> None:
        logger.error("unhandled UI background error (%s): %s", label, message)
        self.statusBar().showMessage(
            f"Background task failed ({label}): {message}", 8000
        )

    # -- status ----------------------------------------------------------
    def _refresh_status_now(self) -> None:
        if self._status_busy or self._shutdown_done or not self._bootstrap_done:
            return
        self._status_busy = True
        self._bridge.submit_coro(
            self._backend.status,
            on_result=self._on_status,
            on_error=self._on_status_error,
            label="refresh status",
        )

    def _on_status(self, status: dict) -> None:
        self._status_busy = False
        if self._shutdown_done:
            return
        self._status_error = None
        self._apply_status(status)

    def _on_status_error(self, error: BaseException) -> None:
        self._status_busy = False
        if self._shutdown_done:
            return
        logger.error("status refresh failed: %s", error)
        self._status_error = str(error)
        self._service_label.setText("Service: status unavailable")
        self._show_banner(
            "Service status unavailable",
            f"{type(error).__name__}: {error}",
            action="Retry",
            mode="status",
        )

    def _apply_status(self, status: dict) -> None:
        self._last_status = dict(status)
        previous_running = self._service_running
        previous_mode = self._mode
        mode = status.get("mode")
        running = bool(status.get("service_running"))
        self._mode = str(mode) if mode else None
        self._service_running = running
        self._paused = bool(status.get("paused"))
        self._consent_granted = bool(status.get("consent_granted"))
        self._pending = int(status.get("pending_tasks", 0) or 0)
        capture_enabled = bool(status.get("capture_enabled", self._config.capture.enabled))
        runtime_backend = status.get("backend")
        if running:
            backend_name = runtime_backend or self._config.capture.backend
        else:
            backend_name = f"{self._config.capture.backend} (offline)"
        data_dir = status.get("data_dir") or str(self._config.data_path())
        self._image_loader.set_root(data_dir)

        if running:
            self._service_label.setText("Service: running")
            self._service_label.setToolTip(f"Connected to the background service · {data_dir}")
        else:
            self._service_label.setText("Service: offline · local read-only")
            self._service_label.setToolTip(
                f"Background service not running. Local data: {data_dir}"
            )

        if not running:
            capture_state = "offline"
        elif not capture_enabled:
            capture_state = "disabled"
        elif not status.get("consent_granted"):
            capture_state = "awaiting consent"
        elif self._paused:
            capture_state = "paused"
        elif status.get("running"):
            capture_state = "active"
        else:
            capture_state = "idle"
        self._capture_label.setText(f"Capture: {capture_state}")
        self._update_record_bar(
            running=running,
            capture_enabled=capture_enabled,
            interval=float(status.get("interval_seconds", self._config.capture.interval_seconds)),
            backend=str(backend_name),
            backend_state=str(status.get("backend_state") or "ready"),
            last_capture_ms=status.get("last_capture_ms"),
        )
        self._capture_label.setToolTip(
            f"Interval: {status.get('interval_seconds', '—')} s · "
            f"consent: {'granted' if status.get('consent_granted') else 'not granted'}"
        )
        self._backend_label.setText(f"Backend: {backend_name}")
        self._pending_label.setText(f"Pending: {self._pending}")
        tasks = status.get("tasks") or {}
        self._pending_label.setToolTip(
            "Embedding tasks: "
            + ", ".join(f"{name} {count}" for name, count in sorted(tasks.items()))
            if tasks
            else "No embedding task information"
        )

        storage = status.get("storage") or {}
        snapshots = int(storage.get("snapshots", 0) or 0)
        total_bytes = int(storage.get("total_bytes", 0) or 0)
        if storage:
            self._storage_label.setText(
                f"{snapshots:,} snapshot{'s' if snapshots != 1 else ''} · "
                f"{format_bytes(total_bytes)}"
            )
            self._storage_label.setToolTip(f"Data directory: {data_dir}")
        else:
            self._storage_label.setText("No storage statistics available")

        if running:
            self._banner.setVisible(False)
            self._banner_mode = "start"
        elif not self._service_busy and self._status_error is None:
            self._show_banner(
                "Background service is offline",
                "Showing local data in read-only mode. Capture, deletion, consent and "
                "manual capture require the background service.",
                action="Start service",
                mode="start",
            )
        elif self._service_busy:
            self._show_banner(
                "Starting background service…",
                "Launching the capture daemon. This can take a few seconds.",
                action=None,
            )

        self._update_embedding_label()
        self._update_controls()
        self.timeline_page.set_service_running(running)
        self.settings_page.set_service_running(running)
        self._update_tray()

        if self._pages_activated and (previous_running != running or previous_mode != self._mode):
            self.search_page.reload_applications()
            self.timeline_page.reload_applications()
            self.timeline_page.load_day()
            self.settings_page.activate()

    # -- controls / actions ---------------------------------------------
    def _update_controls(self) -> None:
        busy = self._service_busy or self._action_busy
        self._start_action.setEnabled(not self._service_running and not busy)
        self._stop_action.setEnabled(self._service_running and not busy)
        self._pause_action.setEnabled(self._service_running and not busy)
        self._capture_action.setEnabled(self._service_running and not busy)
        self._pause_action.setText("Resume recording" if self._paused else "Pause recording")
        self._pause_button.setText("Resume recording" if self._paused else "Pause recording")
        self._pause_button.setEnabled(self._service_running and not busy)
        self._capture_button.setEnabled(self._service_running and not busy)
        if not self._banner.isHidden():
            self._banner_button.setEnabled(not busy)

    def _render_record_bar(self) -> None:
        status = self._last_status
        if not status:
            return
        self._update_record_bar(
            running=bool(status.get("service_running")),
            capture_enabled=bool(status.get("capture_enabled", self._config.capture.enabled)),
            interval=float(status.get("interval_seconds", self._config.capture.interval_seconds)),
            backend=str(status.get("backend") or self._config.capture.backend),
            backend_state=str(status.get("backend_state") or "ready"),
            last_capture_ms=status.get("last_capture_ms"),
        )

    def start_service(self) -> None:
        if self._service_busy or self._service_running or not self._bootstrap_done:
            return
        self._service_busy = True
        self._update_controls()
        self._show_banner(
            "Starting background service…",
            "Launching the capture daemon. This can take a few seconds.",
            action=None,
        )
        self._bridge.submit_coro(
            self._backend.start_service,
            on_result=self._on_service_started,
            on_error=self._on_service_start_error,
            label="start service",
        )

    def _on_service_started(self, result: dict) -> None:
        self._service_busy = False
        started = bool(result.get("started")) or result.get("reason") == "already-running"
        if started:
            self.statusBar().showMessage("Background service started.", 5000)
            self._status_error = None
            self._refresh_status_now()
            self._check_embedding()
            return
        reason = result.get("reason") or "unknown error"
        log_path = result.get("log")
        detail = f"Reason: {reason}"
        if log_path:
            detail += f"\nLog: {log_path}"
        self._show_banner(
            "Background service did not start",
            detail,
            action="Retry",
            mode="start",
        )
        QMessageBox.critical(
            self,
            "Could not start the service",
            f"The background service did not start.\n\n{detail}",
        )

    def _on_service_start_error(self, error: BaseException) -> None:
        self._service_busy = False
        self._show_banner(
            "Background service did not start",
            f"{type(error).__name__}: {error}",
            action="Retry",
            mode="start",
        )
        self._update_controls()
        QMessageBox.critical(
            self,
            "Could not start the service",
            f"The background service could not be started:\n\n{error}",
        )

    def stop_service(self) -> None:
        if self._service_busy or not self._service_running:
            return
        answer = QMessageBox.question(
            self,
            "Stop background service",
            "Stop the background service?\n\n"
            "Screen capture and indexing will stop. This window will switch to "
            "read-only access to locally stored snapshots.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._service_busy = True
        self._update_controls()
        self._show_banner(
            "Stopping background service…",
            "Waiting for the daemon to shut down.",
            action=None,
        )
        self._bridge.submit_coro(
            self._backend.stop_service,
            on_result=self._on_service_stopped,
            on_error=self._on_service_stop_error,
            label="stop service",
        )

    def _on_service_stopped(self, _result: dict) -> None:
        self._service_busy = False
        self._status_error = None
        self.statusBar().showMessage("Background service stopped.", 5000)
        self._refresh_status_now()

    def _on_service_stop_error(self, error: BaseException) -> None:
        self._service_busy = False
        logger.error("stopping the service failed: %s", error)
        self._show_banner(
            "Could not stop the background service",
            f"{type(error).__name__}: {error}",
            action="Retry",
            mode="start",
        )
        self._update_controls()
        QMessageBox.critical(
            self,
            "Could not stop the service",
            f"The background service could not be stopped:\n\n{error}",
        )

    def toggle_capture(self) -> None:
        if self._action_busy or self._service_busy:
            return
        if not self._service_running:
            self.start_service()
            return
        if not self._consent_granted:
            self._nav.setCurrentRow(2)
            QMessageBox.information(
                self,
                "Consent required",
                "Recording is stopped until you grant consent in Settings. "
                "Recall stores screenshots locally and sends a downscaled image "
                "plus OCR text to your embedding server.",
            )
            return
        if not self._config.capture.enabled:
            self._nav.setCurrentRow(2)
            QMessageBox.information(
                self,
                "Capture disabled",
                "Capture is disabled in Settings. Enable it and restart the "
                "background service.",
            )
            return
        self._action_busy = True
        self._update_controls()
        resume = self._paused
        factory = self._backend.resume_capture if resume else self._backend.pause_capture

        def done(result: dict) -> None:
            self._action_busy = False
            # Update immediately (the periodic status refresh may arrive later);
            # otherwise a second click during that window acts on stale state.
            self._paused = not resume
            self._pause_button.setText(
                "Resume recording" if self._paused else "Pause recording"
            )
            self._pause_action.setText(
                "Resume recording" if self._paused else "Pause recording"
            )
            self._render_record_bar()
            if resume and result.get("reason") == "consent_required":
                QMessageBox.information(
                    self,
                    "Consent required",
                    "Capture consent is not granted. Grant consent in Settings before "
                    "resuming capture.",
                )
            else:
                self.statusBar().showMessage(
                    "Capture resumed." if resume else "Capture paused.", 4000
                )
            self._refresh_status_now()

        def failed(error: BaseException) -> None:
            self._action_busy = False
            self._update_controls()
            QMessageBox.critical(
                self, "Capture control failed", f"{type(error).__name__}: {error}"
            )

        self._bridge.submit_coro(
            factory,
            on_result=done,
            on_error=failed,
            label="resume capture" if resume else "pause capture",
        )

    def capture_now(self) -> None:
        if self._action_busy:
            return
        if not self._service_running:
            QMessageBox.information(
                self,
                "Background service required",
                "Start the background service before capturing a frame.",
            )
            return
        self._action_busy = True
        self._update_controls()

        def done(frames: int) -> None:
            self._action_busy = False
            self._refresh_status_now()
            if self._pages_activated:
                self.timeline_page.load_day()
            if frames > 0:
                self.statusBar().showMessage(
                    f"Captured {frames} frame{'s' if frames != 1 else ''}.", 4000
                )
            else:
                QMessageBox.information(
                    self,
                    "No frames captured",
                    "The capture backend returned no frames. Check that capture is "
                    "enabled and the selected backend is available.",
                )

        def failed(error: BaseException) -> None:
            self._action_busy = False
            self._update_controls()
            QMessageBox.critical(
                self, "Capture failed", f"Could not capture a frame:\n\n{error}"
            )

        self._bridge.submit_coro(
            self._backend.capture_now,
            on_result=done,
            on_error=failed,
            label="capture now",
        )

    # -- embedding indicator --------------------------------------------
    def _check_embedding(self) -> None:
        if self._embedding_busy or self._shutdown_done:
            return
        self._embedding_busy = True
        if self._embedding_state == "unknown":
            self._embedding_label.setText("Embedding: checking…")

        def done(healthy: bool) -> None:
            self._embedding_busy = False
            self._embedding_state = "online" if healthy else "offline"
            self._update_embedding_label()

        def failed(error: BaseException) -> None:
            self._embedding_busy = False
            self._embedding_state = "offline"
            self._embedding_label.setToolTip(str(error))
            logger.warning("embedding health check failed: %s", error)
            self._update_embedding_label()

        self._bridge.submit_coro(
            self._backend.embedding_health,
            on_result=done,
            on_error=failed,
            label="embedding health",
        )

    def _update_embedding_label(self) -> None:
        state = self._embedding_state
        if state == "online":
            self._embedding_label.setText("Embedding: online")
        elif state == "offline":
            self._embedding_label.setText("Embedding: offline")
        elif self._embedding_busy:
            self._embedding_label.setText("Embedding: checking…")
        else:
            self._embedding_label.setText("Embedding: unknown")
        if state != "offline":
            model = (self._last_status.get("embedding") or {}).get("model") \
                or self._config.embedding.model
            base_url = (self._last_status.get("embedding") or {}).get("base_url") \
                or self._config.embedding.base_url
            self._embedding_label.setToolTip(f"{model}\n{base_url}")

    def _on_embedding_offline(self) -> None:
        self._embedding_state = "offline"
        self._update_embedding_label()

    def _on_embedding_checked(self, online: bool) -> None:
        self._embedding_state = "online" if online else "offline"
        self._update_embedding_label()

    # -- banner ----------------------------------------------------------
    def _show_banner(
        self,
        title: str,
        body: str,
        *,
        action: str | None,
        mode: str = "start",
    ) -> None:
        self._banner_title.setText(title)
        self._banner_body.setText(body)
        self._banner_mode = mode
        if action:
            self._banner_button.setText(action)
            self._banner_button.show()
            self._banner_button.setEnabled(not (self._service_busy or self._action_busy))
        else:
            self._banner_button.hide()
        self._banner.setVisible(True)

    def _banner_action(self) -> None:
        if self._banner_mode == "backend":
            self._start_backend()
        elif self._banner_mode == "status":
            self._status_error = None
            self._refresh_status_now()
        else:
            self.start_service()

    # -- consent / tray --------------------------------------------------
    def _on_consent_changed(self, _granted: bool) -> None:
        self._refresh_status_now()

    def attach_tray(self, tray: "SystemTray | None") -> None:
        self._tray = tray
        self._update_tray()

    def _update_tray(self) -> None:
        if self._tray is not None:
            self._tray.set_state(
                service_running=self._service_running,
                paused=self._paused,
                pending=self._pending,
            )

    # -- window / lifecycle ---------------------------------------------
    def open_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_application(self) -> None:
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        self.shutdown()
        event.accept()
        super().closeEvent(event)

    def shutdown(self) -> None:
        """Stop timers, the tray and the worker bridge; close the facade."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._status_timer.stop()
        self._embedding_timer.stop()
        if self._tray is not None:
            try:
                self._tray.dispose()
            except Exception:  # pragma: no cover - desktop dependent
                logger.exception("tray cleanup failed")
            self._tray = None
        try:
            self._bridge.shutdown(self._backend.aclose)
        except Exception:  # pragma: no cover - shutdown must finish
            logger.exception("async bridge shutdown failed")
