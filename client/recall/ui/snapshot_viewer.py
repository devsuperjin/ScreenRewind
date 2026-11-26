"""Full snapshot viewer with image zoom, OCR text and bounding-box overlay."""

from __future__ import annotations

import logging

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from recall.ui.async_bridge import AsyncBridge
from recall.ui.backend import Backend, SnapshotInfo
from recall.ui.widgets import ImageLoader, application_text, format_timestamp

logger = logging.getLogger(__name__)

_BOX_COLOR = QColor("#ff5c5c")


class SnapshotViewer(QDialog):
    """Non-modal snapshot detail window.

    OCR bounding boxes are stored in original screenshot pixel coordinates, so
    they are added as children of the full-resolution pixmap item and scale with
    the view transform.
    """

    snapshot_deleted = Signal(str)

    def __init__(
        self,
        backend: Backend,
        bridge: AsyncBridge,
        image_loader: ImageLoader,
        snapshot_id: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._bridge = bridge
        self._image_loader = image_loader
        self._snapshot_id = snapshot_id
        self._detail: SnapshotInfo | None = None
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list[QGraphicsRectItem] = []
        self._fit_mode = True
        self._deleting = False
        self._closed = False

        self.setWindowTitle("Snapshot — Recall")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(1160, 780)
        self._build_ui()
        self._load_detail()

    # -- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self._title = QLabel("Snapshot")
        self._title.setObjectName("PageTitle")
        self._subtitle = QLabel("Loading snapshot…")
        self._subtitle.setObjectName("PageSubtitle")
        self._subtitle.setWordWrap(True)
        title_box.addWidget(self._title)
        title_box.addWidget(self._subtitle)
        header.addLayout(title_box, 1)
        self._delete_button = QPushButton("Delete snapshot")
        self._delete_button.setProperty("danger", True)
        self._delete_button.clicked.connect(self._delete_snapshot)
        self._delete_button.setEnabled(False)
        header.addWidget(self._delete_button, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(self._muted_label("Zoom"))
        for text, slot, tip in (
            ("−", self._zoom_out, "Zoom out (Ctrl+-)"),
            ("+", self._zoom_in, "Zoom in (Ctrl++)"),
            ("Fit", self._fit_image, "Fit image (Ctrl+0)"),
            ("1:1", self._reset_zoom, "Actual pixels"),
        ):
            button = QPushButton(text)
            button.setProperty("flat", True)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            toolbar.addWidget(button)
        self._zoom_label = QLabel("—")
        self._zoom_label.setProperty("muted", True)
        toolbar.addWidget(self._zoom_label)
        toolbar.addStretch(1)
        self._overlay_check = QCheckBox("Show OCR boxes")
        self._overlay_check.toggled.connect(self._set_overlay_visible)
        self._overlay_check.setEnabled(False)
        toolbar.addWidget(self._overlay_check)
        layout.addLayout(toolbar)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._scene = QGraphicsScene(self)
        self._view = QGraphicsView(self._scene, self)
        self._view.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self._view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._view.setMinimumSize(560, 400)
        self._splitter.addWidget(self._view)
        self._splitter.addWidget(self._build_side_panel())
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        self._splitter.setSizes([800, 340])
        layout.addWidget(self._splitter, 1)

        self._footer = QLabel("")
        self._footer.setProperty("muted", True)
        layout.addWidget(self._footer)

        for keys, slot in (
            (QKeySequence.StandardKey.ZoomIn, self._zoom_in),
            (QKeySequence.StandardKey.ZoomOut, self._zoom_out),
            (QKeySequence("Ctrl+0"), self._fit_image),
        ):
            QShortcut(QKeySequence(keys), self, activated=slot)

        self._show_placeholder("Loading screenshot…")

    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 4, 4, 4)
        layout.setSpacing(8)

        meta = QFormLayout()
        meta.setContentsMargins(0, 0, 0, 0)
        meta.setHorizontalSpacing(12)
        meta.setVerticalSpacing(6)
        self._time_value = self._value_label()
        self._app_value = self._value_label()
        self._window_value = self._value_label()
        self._ocr_status_value = self._value_label()
        self._embedding_status_value = self._value_label()
        self._resolution_value = self._value_label()
        meta.addRow(self._muted_label("Timestamp"), self._time_value)
        meta.addRow(self._muted_label("Application"), self._app_value)
        meta.addRow(self._muted_label("Window"), self._window_value)
        meta.addRow(self._muted_label("OCR"), self._ocr_status_value)
        meta.addRow(self._muted_label("Embedding"), self._embedding_status_value)
        meta.addRow(self._muted_label("Resolution"), self._resolution_value)
        layout.addLayout(meta)

        ocr_label = QLabel("OCR text")
        ocr_label.setObjectName("MetaStrong")
        layout.addWidget(ocr_label)
        self._ocr_view = QPlainTextEdit()
        self._ocr_view.setReadOnly(True)
        self._ocr_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        fixed = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        fixed.setPointSize(9)
        self._ocr_view.setFont(fixed)
        self._ocr_view.setPlaceholderText("No OCR text was extracted for this snapshot.")
        layout.addWidget(self._ocr_view, 1)
        self._block_count = QLabel("")
        self._block_count.setProperty("muted", True)
        layout.addWidget(self._block_count)
        return panel

    @staticmethod
    def _muted_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("muted", True)
        return label

    @staticmethod
    def _value_label() -> QLabel:
        label = QLabel("—")
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    # -- data ------------------------------------------------------------
    def _load_detail(self) -> None:
        self._bridge.submit_coro(
            lambda: self._backend.get_snapshot(self._snapshot_id),
            on_result=self._on_detail,
            on_error=self._on_detail_error,
            label=f"snapshot {self._snapshot_id[:8]}",
        )

    def _on_detail(self, detail: SnapshotInfo | None) -> None:
        if self._closed:
            return
        if detail is None:
            self._title.setText("Snapshot not found")
            self._subtitle.setText("It may have been deleted from another window.")
            self._show_placeholder("This snapshot is no longer available.")
            self._delete_button.setEnabled(False)
            return
        self._detail = detail
        self.setWindowTitle(
            f"{application_text(detail.application)} — "
            f"{format_timestamp(detail.timestamp_ms)} — Recall"
        )
        self._title.setText(format_timestamp(detail.timestamp_ms))
        window = detail.window_title or "No window title"
        self._subtitle.setText(f"{application_text(detail.application)}  ·  {window}")
        self._time_value.setText(format_timestamp(detail.timestamp_ms, "%Y-%m-%d %H:%M:%S"))
        self._app_value.setText(application_text(detail.application))
        self._window_value.setText(window)
        self._ocr_status_value.setText(detail.ocr_status or "unknown")
        self._embedding_status_value.setText(
            f"{detail.embedding_status or 'unknown'} ({detail.status or 'unknown'})"
        )
        resolution = (
            f"{detail.width} × {detail.height}" if detail.width and detail.height else "unknown"
        )
        self._resolution_value.setText(resolution)
        self._ocr_view.setPlainText(detail.ocr_text or "")
        self._block_count.setText(
            f"{len(detail.ocr_blocks)} OCR bounding box(es)"
            if detail.ocr_blocks
            else "No OCR bounding boxes stored"
        )
        self._overlay_check.setEnabled(bool(detail.ocr_blocks))
        self._delete_button.setEnabled(self._backend.write_allowed and not self._deleting)
        self._delete_button.setToolTip(
            ""
            if self._backend.write_allowed
            else "Start the background service to delete snapshots."
        )
        self._footer.setText(
            f"Snapshot ID: {detail.id}  ·  Screen: {detail.screen_id or 'unknown'}"
        )

        path = self._backend.resolve_image(detail.image_path)
        if path is None:
            self._show_placeholder("The screenshot file is missing.")
            return
        self._image_loader.load(
            str(path),
            self._on_image,
            size=None,
        )

    def _on_detail_error(self, error: BaseException) -> None:
        if self._closed:
            return
        self._title.setText("Could not load snapshot")
        self._subtitle.setText(str(error))
        self._show_placeholder(f"Could not load this snapshot:\n{error}")

    # -- image / overlay -------------------------------------------------
    def _on_image(self, pixmap: QPixmap | None) -> None:
        if self._closed:
            return
        if pixmap is None or pixmap.isNull():
            self._show_placeholder("The screenshot file is missing or unreadable.")
            return
        self._scene.clear()
        self._overlay_items.clear()
        self._pixmap_item = QGraphicsPixmapItem(pixmap)
        self._pixmap_item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
        )
        self._scene.addItem(self._pixmap_item)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        if self._detail is not None:
            self._build_overlay(self._detail)
        self._update_zoom_label()
        QTimer.singleShot(0, self._fit_image)

    def _build_overlay(self, detail: SnapshotInfo) -> None:
        if self._pixmap_item is None:
            return
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items.clear()
        visible = self._overlay_check.isChecked()
        # Stored bboxes are in original screenshot pixels; the pixmap item is
        # also at original resolution, so no coordinate conversion is needed.
        for block in detail.ocr_blocks:
            if len(block.bbox) < 2:
                continue
            xs = [point[0] for point in block.bbox]
            ys = [point[1] for point in block.bbox]
            rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            if rect.width() <= 0 or rect.height() <= 0:
                continue
            item = QGraphicsRectItem(rect, self._pixmap_item)
            pen = QPen(_BOX_COLOR)
            pen.setWidthF(2.0)
            pen.setCosmetic(True)
            item.setPen(pen)
            fill = QColor(_BOX_COLOR)
            fill.setAlpha(34)
            item.setBrush(fill)
            item.setToolTip(block.text)
            item.setZValue(10)
            item.setVisible(visible)
            self._overlay_items.append(item)

    def _set_overlay_visible(self, visible: bool) -> None:
        for item in self._overlay_items:
            item.setVisible(visible)

    def _show_placeholder(self, text: str) -> None:
        self._scene.clear()
        self._pixmap_item = None
        self._overlay_items.clear()
        item = QGraphicsTextItem(text)
        color = self.palette().color(QPalette.ColorRole.WindowText)
        item.setDefaultTextColor(color)
        font = item.font()
        font.setPointSize(12)
        item.setFont(font)
        item.setPos(18, 18)
        self._scene.addItem(item)
        self._scene.setSceneRect(item.boundingRect().adjusted(-18, -18, 18, 18))
        self._zoom_label.setText("—")

    # -- zoom ------------------------------------------------------------
    def _zoom_in(self) -> None:
        self._zoom(1.25)

    def _zoom_out(self) -> None:
        self._zoom(0.8)

    def _zoom(self, factor: float) -> None:
        if self._pixmap_item is None:
            return
        scale = self._view.transform().m11()
        target = scale * factor
        if target < 0.05 or target > 16.0:
            return
        self._view.scale(factor, factor)
        self._fit_mode = False
        self._update_zoom_label()

    def _fit_image(self) -> None:
        if self._closed or self._pixmap_item is None:
            return
        self._view.fitInView(
            self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
        )
        self._fit_mode = True
        self._update_zoom_label()

    def _reset_zoom(self) -> None:
        if self._pixmap_item is None:
            return
        self._view.resetTransform()
        self._view.centerOn(self._pixmap_item)
        self._fit_mode = False
        self._update_zoom_label()

    def _update_zoom_label(self) -> None:
        scale = self._view.transform().m11()
        text = f"{scale * 100:.0f}%"
        self._zoom_label.setText(f"Fit · {text}" if self._fit_mode else text)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if self._fit_mode and self._pixmap_item is not None:
            QTimer.singleShot(0, self._fit_image)

    # -- delete ----------------------------------------------------------
    def _delete_snapshot(self) -> None:
        if self._deleting or self._detail is None:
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
            "Permanently delete this snapshot?\n\n"
            "The screenshot file, OCR text and embedding vector will be removed. "
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._deleting = True
        self._delete_button.setEnabled(False)
        self._delete_button.setText("Deleting…")
        self._bridge.submit_coro(
            lambda: self._backend.delete_snapshot(self._snapshot_id),
            on_result=self._on_deleted,
            on_error=self._on_delete_error,
            label="delete snapshot",
        )

    def _on_deleted(self, deleted: bool) -> None:
        self._deleting = False
        if not deleted:
            QMessageBox.information(
                self,
                "Snapshot not found",
                "This snapshot no longer exists; it may already have been deleted.",
            )
        self.snapshot_deleted.emit(self._snapshot_id)
        self.accept()

    def _on_delete_error(self, error: BaseException) -> None:
        self._deleting = False
        self._delete_button.setText("Delete snapshot")
        self._delete_button.setEnabled(self._backend.write_allowed)
        QMessageBox.critical(
            self, "Delete failed", f"Could not delete this snapshot:\n\n{error}"
        )

    # -- lifecycle -------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._closed = True
        super().closeEvent(event)
