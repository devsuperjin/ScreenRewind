"""Day-based timeline of captured snapshots with lazy thumbnails and deletion."""

from __future__ import annotations

import logging
from datetime import datetime

from PySide6.QtCore import QDate, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from recall.ui.async_bridge import AsyncBridge
from recall.ui.backend import Backend, SnapshotInfo, ServiceOfflineError
from recall.ui.snapshot_viewer import SnapshotViewer
from recall.ui.widgets import (
    ImageLoader,
    PageHeader,
    StatePanel,
    application_text,
    format_timestamp,
    shorten_text,
    window_text,
)
from recall.utils.timeutil import day_bounds_ms

logger = logging.getLogger(__name__)


class TimelineRow(QFrame):
    """One snapshot row: thumbnail, metadata, delete action and open-on-click."""

    open_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, snapshot: SnapshotInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.snapshot = snapshot
        self.setObjectName("Card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Click to open this snapshot")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(13)

        self.thumbnail = QLabel("Loading…")
        self.thumbnail.setObjectName("Thumb")
        self.thumbnail.setFixedSize(160, 96)
        self.thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumbnail.setWordWrap(True)
        layout.addWidget(self.thumbnail, 0, Qt.AlignmentFlag.AlignTop)

        info = QVBoxLayout()
        info.setSpacing(4)
        first = QHBoxLayout()
        first.setSpacing(8)
        time_label = QLabel(format_timestamp(snapshot.timestamp_ms, "%H:%M:%S"))
        time_label.setObjectName("MetaStrong")
        first.addWidget(time_label)
        app_chip = QLabel(application_text(snapshot.application))
        app_chip.setObjectName("Chip")
        first.addWidget(app_chip)
        status_chip = QLabel(snapshot.status or "UNKNOWN")
        status_chip.setObjectName("Chip")
        first.addWidget(status_chip)
        first.addStretch(1)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setProperty("danger", True)
        self.delete_button.setToolTip("Delete this snapshot")
        self.delete_button.clicked.connect(
            lambda: self.delete_requested.emit(self.snapshot.id)
        )
        first.addWidget(self.delete_button)
        info.addLayout(first)

        title = QLabel(window_text(snapshot.window_title))
        title.setObjectName("CardTitle")
        title.setWordWrap(True)
        info.addWidget(title)
        snippet = shorten_text(snapshot.ocr_text, 220)
        snippet_label = QLabel(snippet or "No OCR text was extracted.")
        snippet_label.setObjectName("CardSnippet")
        snippet_label.setWordWrap(True)
        snippet_label.setMaximumHeight(38)
        info.addWidget(snippet_label)
        info.addStretch(1)
        layout.addLayout(info, 1)

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        if pixmap is None or pixmap.isNull():
            self.thumbnail.setText("No preview")
            return
        self.thumbnail.setPixmap(pixmap)

    def set_can_delete(self, allowed: bool) -> None:
        self.delete_button.setEnabled(allowed)
        self.delete_button.setToolTip(
            "Delete this snapshot"
            if allowed
            else "Start the background service to delete snapshots."
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.open_requested.emit(self.snapshot.id)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.open_requested.emit(self.snapshot.id)
            event.accept()
            return
        super().keyPressEvent(event)


class TimelinePage(QWidget):
    """Browse the snapshots captured on one local calendar day."""

    def __init__(
        self,
        backend: Backend,
        bridge: AsyncBridge,
        image_loader: ImageLoader,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._bridge = bridge
        self._image_loader = image_loader
        self._rows: dict[str, TimelineRow] = {}
        self._viewer: SnapshotViewer | None = None
        self._ready = False
        self._busy = False
        self._apps_busy = False
        self._generation = 0
        self._service_running = False
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(10_000)
        self._auto_timer.timeout.connect(self._auto_refresh)
        self._auto_timer.start()
        self._build_ui()
        self._show_empty_state()

    # -- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 14)
        layout.setSpacing(12)
        self._header = PageHeader("Timeline", "")
        layout.addWidget(self._header)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.date_edit = QDateEdit(QDate.currentDate())
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        self.date_edit.setMinimumWidth(140)
        self.date_edit.dateChanged.connect(self._on_date_changed)
        controls.addWidget(QLabel("Day"))
        controls.addWidget(self.date_edit)
        today_button = QPushButton("Today")
        today_button.clicked.connect(self._go_today)
        controls.addWidget(today_button)
        controls.addSpacing(10)
        controls.addWidget(QLabel("Application"))
        self.app_combo = QComboBox()
        self.app_combo.addItem("All", None)
        self.app_combo.setMinimumWidth(180)
        self.app_combo.currentIndexChanged.connect(self._on_filter_changed)
        controls.addWidget(self.app_combo)
        controls.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setProperty("muted", True)
        controls.addWidget(self.count_label)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.load_day)
        controls.addWidget(self.refresh_button)
        layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._content = QWidget()
        self._content.setObjectName("Content")
        self._rows_layout = QVBoxLayout(self._content)
        self._rows_layout.setContentsMargins(0, 2, 6, 6)
        self._rows_layout.setSpacing(9)
        self.state_panel = StatePanel(self._content)
        self.state_panel.action_clicked.connect(self.load_day)
        self._rows_layout.addWidget(self.state_panel)
        self._rows_layout.addStretch(1)
        self.scroll.setWidget(self._content)
        layout.addWidget(self.scroll, 1)

    # -- lifecycle -------------------------------------------------------
    def activate(self) -> None:
        if self._ready:
            return
        self._ready = True
        self._load_applications()
        self.load_day()

    def reload_applications(self) -> None:
        if self._ready:
            self._load_applications()

    def _auto_refresh(self) -> None:
        """Pick up snapshots captured while the page stays open."""
        if not self._ready or self._busy or not self._service_running:
            return
        if not self.isVisible():
            return
        self.load_day()

    def set_service_running(self, running: bool) -> None:
        self._service_running = running
        for row in self._rows.values():
            row.set_can_delete(running)

    def _load_applications(self) -> None:
        if self._apps_busy:
            return
        self._apps_busy = True

        def done(applications: list[str]) -> None:
            self._apps_busy = False
            selected = self.app_combo.currentData()
            self.app_combo.blockSignals(True)
            self.app_combo.clear()
            self.app_combo.addItem("All", None)
            for name in applications:
                self.app_combo.addItem(name, name)
            index = self.app_combo.findData(selected) if selected else -1
            self.app_combo.setCurrentIndex(index if index >= 0 else 0)
            self.app_combo.blockSignals(False)

        def failed(error: BaseException) -> None:
            self._apps_busy = False
            logger.warning("cannot load applications: %s", error)

        self._bridge.submit_coro(
            self._backend.applications,
            on_result=done,
            on_error=failed,
            label="load applications",
        )

    # -- date / filters --------------------------------------------------
    def _selected_day(self) -> datetime:
        value = self.date_edit.date()
        return datetime(value.year(), value.month(), value.day())

    def _on_date_changed(self, _date: QDate) -> None:
        self.load_day()

    def _on_filter_changed(self, _index: int) -> None:
        if self._ready:
            self.load_day()

    def _go_today(self) -> None:
        target = QDate.currentDate()
        if self.date_edit.date() == target:
            self.load_day()
        else:
            self.date_edit.setDate(target)

    # -- loading ---------------------------------------------------------
    def load_day(self) -> None:
        if not self._ready:
            return
        day = self._selected_day()
        start_ms, end_ms = day_bounds_ms(day)
        application = self.app_combo.currentData()
        self._generation += 1
        generation = self._generation
        self._busy = True
        self.refresh_button.setEnabled(False)
        self.progress.show()
        self._header.set_subtitle(day.strftime("%A, %B %d, %Y"))
        self._clear_rows()
        self.state_panel.show_message(
            "Loading snapshots…", "Reading your local history for this day."
        )
        self.count_label.setText("")

        self._bridge.submit_coro(
            lambda: self._backend.timeline(start_ms, end_ms, application),
            on_result=lambda snapshots: self._on_snapshots(generation, snapshots),
            on_error=lambda error: self._on_error(generation, error),
            label="load timeline",
        )

    def _finish_busy(self) -> None:
        self._busy = False
        self.refresh_button.setEnabled(True)
        self.progress.hide()

    def _clear_rows(self) -> None:
        for row in self._rows.values():
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()

    def _on_snapshots(self, generation: int, snapshots: list[SnapshotInfo]) -> None:
        if generation != self._generation:
            return
        self._finish_busy()
        self._clear_rows()
        self.scroll.verticalScrollBar().setValue(0)
        if not snapshots:
            self.count_label.setText("0 snapshots")
            self._show_empty_state()
            return
        self.count_label.setText(
            f"{len(snapshots)} snapshot{'s' if len(snapshots) != 1 else ''}"
        )
        self.state_panel.hide()
        insertion = max(0, self._rows_layout.count() - 1)
        for snapshot in snapshots:
            row = TimelineRow(snapshot, self._content)
            row.set_can_delete(self._service_running)
            row.open_requested.connect(self.open_snapshot)
            row.delete_requested.connect(self.delete_snapshot)
            self._rows_layout.insertWidget(insertion, row)
            insertion += 1
            self._rows[snapshot.id] = row
            relative = snapshot.thumbnail_path or snapshot.image_path
            self._image_loader.load(
                relative,
                row.set_pixmap,
                size=QSize(160, 96),
            )

    def _on_error(self, generation: int, error: BaseException) -> None:
        if generation != self._generation:
            return
        self._finish_busy()
        self._clear_rows()
        self.scroll.verticalScrollBar().setValue(0)
        self.count_label.setText("Timeline unavailable")
        body = str(error)
        if isinstance(error, ServiceOfflineError):
            body = f"{body} Start the background service and refresh."
        self.state_panel.show_message(
            "Could not load the timeline", body, action="Retry", severity="error"
        )

    def _show_empty_state(self) -> None:
        day = self._selected_day().strftime("%B %d, %Y")
        self.state_panel.show_message(
            "No snapshots for this day",
            f"Recall has no stored screenshots for {day}. Capture may be paused or "
            "disabled, or you may be looking at the wrong day.",
        )

    # -- actions ---------------------------------------------------------
    def open_snapshot(self, snapshot_id: str) -> None:
        if self._viewer is not None:
            self._viewer.close()
        viewer = SnapshotViewer(
            self._backend, self._bridge, self._image_loader, snapshot_id, self
        )
        viewer.snapshot_deleted.connect(self._on_snapshot_deleted)
        viewer.destroyed.connect(
            lambda *_args, target=viewer: self._forget_viewer(target)
        )
        self._viewer = viewer
        viewer.show()
        viewer.raise_()
        viewer.activateWindow()

    def _forget_viewer(self, target: SnapshotViewer) -> None:
        if self._viewer is target:
            self._viewer = None

    def _on_snapshot_deleted(self, snapshot_id: str) -> None:
        logger.info("snapshot %s deleted from the timeline viewer", snapshot_id[:8])
        self.load_day()

    def delete_snapshot(self, snapshot_id: str) -> None:
        row = self._rows.get(snapshot_id)
        if row is None:
            return
        if not self._backend.write_allowed:
            QMessageBox.information(
                self,
                "Background service required",
                "Start the background service before deleting snapshots.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Delete snapshot",
            f"Delete the snapshot from {format_timestamp(row.snapshot.timestamp_ms)}?\n\n"
            "The screenshot file, OCR text and embedding vector will be permanently "
            "removed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        row.delete_button.setEnabled(False)
        row.delete_button.setText("Deleting…")

        def done(deleted: bool) -> None:
            if not deleted:
                QMessageBox.information(
                    self,
                    "Snapshot not found",
                    "This snapshot no longer exists; it may already have been deleted.",
                )
            self.load_day()

        def failed(error: BaseException) -> None:
            current = self._rows.get(snapshot_id)
            if current is not None:
                current.delete_button.setText("Delete")
                current.set_can_delete(self._service_running)
            QMessageBox.critical(
                self, "Delete failed", f"Could not delete this snapshot:\n\n{error}"
            )

        self._bridge.submit_coro(
            lambda: self._backend.delete_snapshot(snapshot_id),
            on_result=done,
            on_error=failed,
            label="delete snapshot",
        )
