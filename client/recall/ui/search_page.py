"""Semantic search page: query, filters, result cards and async loading."""

from __future__ import annotations

import logging

from PySide6.QtCore import QDateTime, QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from recall.models.search import SearchFilters
from recall.ui.async_bridge import AsyncBridge
from recall.ui.backend import Backend, SearchHit, ServiceOfflineError
from recall.ui.snapshot_viewer import SnapshotViewer
from recall.ui.widgets import (
    ImageLoader,
    PageHeader,
    StatePanel,
    application_text,
    format_timestamp,
    shorten_text,
    similarity_text,
    window_text,
)

logger = logging.getLogger(__name__)


class SearchResultCard(QFrame):
    """Clickable result card with a lazily loaded thumbnail."""

    clicked = Signal(str)

    def __init__(self, hit: SearchHit, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hit = hit
        self.setObjectName("Card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"Search result: {window_text(hit.window_title)}")
        self.setToolTip(
            "Click to open the snapshot\n"
            f"Cosine similarity: {max(0.0, min(1.0, hit.similarity)):.3f}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 12, 14, 12)
        layout.setSpacing(14)

        self.thumbnail = QLabel("Loading preview…")
        self.thumbnail.setObjectName("Thumb")
        self.thumbnail.setFixedSize(176, 104)
        self.thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumbnail.setWordWrap(True)
        layout.addWidget(self.thumbnail, 0, Qt.AlignmentFlag.AlignTop)

        info = QVBoxLayout()
        info.setSpacing(5)
        top = QHBoxLayout()
        top.setSpacing(8)
        timestamp = QLabel(format_timestamp(hit.timestamp_ms))
        timestamp.setObjectName("MetaStrong")
        top.addWidget(timestamp)
        app_chip = QLabel(application_text(hit.application))
        app_chip.setObjectName("Chip")
        top.addWidget(app_chip)
        top.addStretch(1)
        score = QLabel(similarity_text(hit.similarity))
        score.setObjectName("Similarity")
        top.addWidget(score)
        info.addLayout(top)

        title = QLabel(window_text(hit.window_title))
        title.setObjectName("CardTitle")
        title.setWordWrap(True)
        info.addWidget(title)

        snippet = shorten_text(hit.ocr_text, 260)
        snippet_label = QLabel(snippet or "No OCR text was extracted for this snapshot.")
        snippet_label.setObjectName("CardSnippet")
        snippet_label.setWordWrap(True)
        snippet_label.setMaximumHeight(54)
        info.addWidget(snippet_label)
        info.addStretch(1)
        layout.addLayout(info, 1)

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        if pixmap is None or pixmap.isNull():
            self.thumbnail.setText("No preview")
            return
        self.thumbnail.setPixmap(pixmap)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit(self.hit.snapshot_id)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(self.hit.snapshot_id)
            event.accept()
            return
        super().keyPressEvent(event)


class SearchPage(QWidget):
    """Natural-language semantic search with optional prefilters."""

    embedding_offline = Signal()

    def __init__(
        self,
        backend: Backend,
        bridge: AsyncBridge,
        image_loader: ImageLoader,
        *,
        default_top_k: int = 20,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._bridge = bridge
        self._image_loader = image_loader
        self._cards: dict[str, SearchResultCard] = {}
        self._viewer: SnapshotViewer | None = None
        self._ready = False
        self._busy = False
        self._apps_busy = False
        self._generation = 0
        self._default_top_k = max(1, min(200, int(default_top_k)))
        self._build_ui()
        self._show_initial_state()

    # -- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 14)
        layout.setSpacing(12)

        self._header = PageHeader(
            "Search",
            "Describe what you remember; Recall matches screenshots by meaning, "
            "not keywords.",
        )
        layout.addWidget(self._header)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        self.query_edit = QLineEdit()
        self.query_edit.setPlaceholderText(
            "e.g. the GPU error I saw in the terminal yesterday"
        )
        self.query_edit.setClearButtonEnabled(True)
        self.query_edit.returnPressed.connect(self.start_search)
        self.query_edit.setMinimumHeight(34)
        search_row.addWidget(self.query_edit, 1)
        self.search_button = QPushButton("Search")
        self.search_button.setProperty("primary", True)
        self.search_button.setMinimumHeight(34)
        self.search_button.setEnabled(False)
        self.search_button.clicked.connect(self.start_search)
        search_row.addWidget(self.search_button)
        layout.addLayout(search_row)

        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.range_check = QCheckBox("Limit time range")
        self.range_check.toggled.connect(self._toggle_range)
        filters.addWidget(self.range_check)
        now = QDateTime.currentDateTime()
        self.from_edit = QDateTimeEdit(now.addDays(-7))
        self.to_edit = QDateTimeEdit(now)
        for edit in (self.from_edit, self.to_edit):
            edit.setDisplayFormat("yyyy-MM-dd HH:mm")
            edit.setCalendarPopup(True)
            edit.setEnabled(False)
            edit.setMinimumWidth(146)
        filters.addWidget(QLabel("From"))
        filters.addWidget(self.from_edit)
        filters.addWidget(QLabel("To"))
        filters.addWidget(self.to_edit)
        filters.addStretch(1)
        layout.addLayout(filters)

        filters2 = QHBoxLayout()
        filters2.setSpacing(8)
        filters2.addWidget(QLabel("Application"))
        self.app_combo = QComboBox()
        self.app_combo.setMinimumWidth(170)
        self.app_combo.addItem("All", None)
        filters2.addWidget(self.app_combo)
        filters2.addSpacing(10)
        filters2.addWidget(QLabel("Top-K"))
        self.top_k_spin = QSpinBox()
        self.top_k_spin.setRange(1, 200)
        self.top_k_spin.setValue(self._default_top_k)
        self.top_k_spin.setMinimumWidth(76)
        filters2.addWidget(self.top_k_spin)
        filters2.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setProperty("muted", True)
        filters2.addWidget(self.count_label)
        layout.addLayout(filters2)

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
        self._results_layout = QVBoxLayout(self._content)
        self._results_layout.setContentsMargins(0, 2, 6, 6)
        self._results_layout.setSpacing(10)
        self.state_panel = StatePanel(self._content)
        self.state_panel.action_clicked.connect(self.start_search)
        self._results_layout.addWidget(self.state_panel)
        self._results_layout.addStretch(1)
        self.scroll.setWidget(self._content)
        layout.addWidget(self.scroll, 1)

    def _show_initial_state(self) -> None:
        self.state_panel.show_message(
            "Search your screen history",
            "Try a description of an application, a document, or an error message. "
            "Matching is semantic and happens entirely on your machine, except for the "
            "embedding request.",
        )

    # -- lifecycle -------------------------------------------------------
    def activate(self) -> None:
        """Called once the backend connection is ready."""
        if self._ready:
            return
        self._ready = True
        self.search_button.setEnabled(True)
        self._load_applications()

    def reload_applications(self) -> None:
        if self._ready:
            self._load_applications()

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

    def _toggle_range(self, enabled: bool) -> None:
        self.from_edit.setEnabled(enabled)
        self.to_edit.setEnabled(enabled)

    # -- search ----------------------------------------------------------
    def start_search(self) -> None:
        if not self._ready or self._busy:
            return
        query = self.query_edit.text().strip()
        if not query:
            self.state_panel.show_message(
                "Enter a search query",
                "Describe what you are looking for, then press Search.",
            )
            self._clear_results()
            self.count_label.setText("")
            return

        filters = SearchFilters(
            start_timestamp_ms=None,
            end_timestamp_ms=None,
            application=self.app_combo.currentData(),
        )
        if self.range_check.isChecked():
            start = self.from_edit.dateTime().toMSecsSinceEpoch()
            end = self.to_edit.dateTime().toMSecsSinceEpoch()
            if end <= start:
                QMessageBox.warning(
                    self,
                    "Invalid time range",
                    "The “To” time must be later than the “From” time.",
                )
                return
            filters = SearchFilters(
                start_timestamp_ms=int(start),
                end_timestamp_ms=int(end),
                application=filters.application,
            )

        top_k = self.top_k_spin.value()
        self._generation += 1
        generation = self._generation
        self._set_busy(True)
        self._clear_results()
        self.count_label.setText("")
        self.state_panel.show_message(
            "Searching…",
            "Encoding your query and looking through the local vector index.",
        )

        self._bridge.submit_coro(
            lambda: self._backend.search(query, top_k, filters),
            on_result=lambda hits: self._on_results(generation, query, hits),
            on_error=lambda error: self._on_error(generation, error),
            label="semantic search",
        )

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.search_button.setEnabled(self._ready and not busy)
        self.search_button.setText("Searching…" if busy else "Search")
        self.progress.setVisible(busy)

    def _clear_results(self) -> None:
        for card in self._cards.values():
            card.setParent(None)
            card.deleteLater()
        self._cards.clear()

    def _on_results(
        self, generation: int, query: str, hits: list[SearchHit]
    ) -> None:
        if generation != self._generation:
            return
        self._set_busy(False)
        self._clear_results()
        self.scroll.verticalScrollBar().setValue(0)
        if not hits:
            self.count_label.setText("0 results")
            self.state_panel.show_message(
                "No matching snapshots",
                f"Nothing in your local history matched “{shorten_text(query, 90)}”. "
                "Try a broader description, another time range, or capture more screens.",
            )
            return

        self.count_label.setText(
            f"{len(hits)} result{'s' if len(hits) != 1 else ''}"
        )
        self.state_panel.hide()
        insertion = max(0, self._results_layout.count() - 1)
        for hit in hits:
            card = SearchResultCard(hit, self._content)
            card.clicked.connect(self.open_snapshot)
            self._results_layout.insertWidget(insertion, card)
            insertion += 1
            self._cards[hit.snapshot_id] = card
            relative = hit.thumbnail_path or hit.image_path
            self._image_loader.load(
                relative,
                card.set_pixmap,
                size=QSize(176, 104),
            )

    def _on_error(self, generation: int, error: BaseException) -> None:
        if generation != self._generation:
            return
        self._set_busy(False)
        self._clear_results()
        self.scroll.verticalScrollBar().setValue(0)
        title, body = self._classify_error(error)
        if title == "Semantic search requires the embedding server":
            self.embedding_offline.emit()
        self.state_panel.show_message(
            title, body, action="Retry search", severity="error"
        )
        self.count_label.setText("Search failed")

    @staticmethod
    def _classify_error(error: BaseException) -> tuple[str, str]:
        from recall.embedding.client import EmbeddingError, EmbeddingUnavailable

        text = str(error)
        lowered = text.lower()
        if (
            isinstance(error, EmbeddingUnavailable)
            or "embeddingunavailable" in lowered
            or "embedding server" in lowered
            or "embedding server unreachable" in lowered
        ):
            return (
                "Semantic search requires the embedding server",
                "Start the embedding server configured in Settings, then retry. "
                f"Details: {text}",
            )
        if isinstance(error, ServiceOfflineError):
            return (
                "Background service unavailable",
                f"{text} Open Settings or start the service, then retry.",
            )
        if isinstance(error, EmbeddingError):
            return (
                "The embedding request failed",
                f"Semantic search requires the embedding server. Details: {text}",
            )
        if "embedding" in lowered:
            return (
                "The embedding request failed",
                f"Semantic search requires the embedding server. Details: {text}",
            )
        return "Search failed", text

    # -- snapshot viewer -------------------------------------------------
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
        card = self._cards.pop(snapshot_id, None)
        if card is not None:
            card.setParent(None)
            card.deleteLater()
        if self.count_label.text().endswith("result") or "results" in self.count_label.text():
            self.count_label.setText(
                f"{len(self._cards)} result{'s' if len(self._cards) != 1 else ''}"
            )
        if not self._cards:
            self.state_panel.show_message(
                "Snapshot deleted",
                "That snapshot has been removed from your local history.",
            )
