"""Settings, embedding connectivity test and capture-consent management."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from recall.config import AppConfig, config_to_yaml
from recall.ui.async_bridge import AsyncBridge
from recall.ui.backend import Backend, EmbeddingReport, ServiceOfflineError
from recall.ui.widgets import PageHeader, set_dynamic_property
from recall.utils.paths import default_config_path

logger = logging.getLogger(__name__)

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BACKENDS = ("auto", "x11", "wayland", "mock")


class SettingsPage(QWidget):
    """Editable configuration plus consent controls."""

    consent_changed = Signal(bool)
    embedding_checked = Signal(bool)

    def __init__(
        self,
        config: AppConfig,
        config_path: str | None,
        backend: Backend,
        bridge: AsyncBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._config_path = config_path
        self._backend = backend
        self._bridge = bridge
        self._service_running = False
        self._consent_state: bool | None = None
        self._consent_busy = False
        self._testing = False
        self._saving = False
        self._build_ui()
        self._load_from_config(config)
        self._update_consent_ui()

    # -- construction ----------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 14)
        outer.setSpacing(12)
        outer.addWidget(
            PageHeader(
                "Settings",
                "Capture, OCR, embedding and privacy. Configuration is stored in a "
                "local YAML file with 0600 permissions.",
            )
        )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("Content")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 2, 8, 8)
        layout.setSpacing(4)

        layout.addWidget(self._build_capture_group())
        layout.addWidget(self._build_ocr_group())
        layout.addWidget(self._build_embedding_group())
        layout.addWidget(self._build_storage_group())
        layout.addWidget(self._build_consent_group())
        layout.addStretch(1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self._path_label = QLabel("")
        self._path_label.setProperty("muted", True)
        self._path_label.setWordWrap(True)
        self._path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        footer.addWidget(self._path_label, 1)
        self.save_button = QPushButton("Save settings")
        self.save_button.setProperty("primary", True)
        self.save_button.clicked.connect(self.save)
        footer.addWidget(self.save_button)
        layout.addLayout(footer)

        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    def _group(self, title: str) -> tuple[QGroupBox, QFormLayout]:
        box = QGroupBox(title)
        form = QFormLayout(box)
        form.setContentsMargins(14, 18, 14, 12)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(9)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return box, form

    def _build_capture_group(self) -> QGroupBox:
        box, form = self._group("Capture")
        self.capture_enabled = QCheckBox("Capture screenshots in the background")
        form.addRow(self.capture_enabled)
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(0.01, 3600.0)
        self.interval_spin.setDecimals(2)
        self.interval_spin.setSingleStep(0.5)
        self.interval_spin.setSuffix(" s")
        form.addRow("Capture interval", self.interval_spin)
        self.backend_combo = QComboBox()
        for name in _BACKENDS:
            self.backend_combo.addItem(name, name)
        form.addRow("Capture backend", self.backend_combo)
        self.monitors_edit = QLineEdit()
        self.monitors_edit.setPlaceholderText("empty = all monitors, e.g. DP-1, HDMI-1")
        form.addRow("Monitors", self.monitors_edit)
        form.addRow(self._hint("Comma-separated monitor names; leave empty to capture all."))
        return box

    def _build_ocr_group(self) -> QGroupBox:
        box, form = self._group("OCR")
        self.ocr_enabled = QCheckBox("Extract text from screenshots")
        form.addRow(self.ocr_enabled)
        self.languages_edit = QLineEdit()
        self.languages_edit.setPlaceholderText("zh, en")
        form.addRow("Languages", self.languages_edit)
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setDecimals(2)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setValue(0.5)
        form.addRow("Minimum confidence", self.confidence_spin)
        form.addRow(self._hint("Comma-separated OCR language codes."))
        return box

    def _build_embedding_group(self) -> QGroupBox:
        box, form = self._group("Embedding server")
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("http://127.0.0.1:8000/v1")
        form.addRow("Base URL", self.base_url_edit)
        self.api_key_env_edit = QLineEdit()
        self.api_key_env_edit.setPlaceholderText("RECALL_EMBEDDING_API_KEY")
        form.addRow("API key env var", self.api_key_env_edit)
        form.addRow(
            self._hint("The API key is read from this environment variable; secrets "
                       "are never written to YAML.")
        )
        self.model_edit = QLineEdit()
        form.addRow("Model", self.model_edit)
        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(0.1, 600.0)
        self.timeout_spin.setDecimals(1)
        self.timeout_spin.setSuffix(" s")
        form.addRow("Request timeout", self.timeout_spin)
        self.concurrency_spin = QSpinBox()
        self.concurrency_spin.setRange(1, 64)
        form.addRow("Concurrency", self.concurrency_spin)
        self.max_pixels_spin = QSpinBox()
        self.max_pixels_spin.setRange(1_000, 2_000_000_000)
        self.max_pixels_spin.setSingleStep(100_000)
        self.max_pixels_spin.setGroupSeparatorShown(True)
        form.addRow("Max image pixels", self.max_pixels_spin)
        test_row = QWidget()
        test_layout = QHBoxLayout(test_row)
        test_layout.setContentsMargins(0, 2, 0, 0)
        test_layout.setSpacing(10)
        self.test_button = QPushButton("Test connection")
        self.test_button.clicked.connect(self.test_connection)
        test_layout.addWidget(self.test_button)
        self.test_result = QLabel("Not tested")
        self.test_result.setObjectName("TestResult")
        self.test_result.setProperty("state", "muted")
        self.test_result.setWordWrap(True)
        test_layout.addWidget(self.test_result, 1)
        form.addRow(test_row)
        form.addRow(
            self._hint("Tests the embedding configuration currently loaded by the "
                       "service. Save and restart before testing edited values.")
        )
        return box

    def _build_storage_group(self) -> QGroupBox:
        box, form = self._group("Storage & privacy")
        self.retention_spin = QSpinBox()
        self.retention_spin.setRange(0, 3650)
        self.retention_spin.setSpecialValueText("Keep forever")
        self.retention_spin.setSuffix(" days")
        form.addRow("Retention", self.retention_spin)
        self.quota_spin = QDoubleSpinBox()
        self.quota_spin.setRange(0.01, 100000.0)
        self.quota_spin.setDecimals(2)
        self.quota_spin.setSuffix(" GB")
        form.addRow("Storage quota", self.quota_spin)
        self.data_dir_edit = QLineEdit()
        self.data_dir_edit.setReadOnly(True)
        self.data_dir_edit.setToolTip("Screenshots, thumbnails, metadata and vectors live here.")
        form.addRow("Data directory", self.data_dir_edit)
        self.excluded_apps_edit = QPlainTextEdit()
        self.excluded_apps_edit.setPlaceholderText("One application per line")
        self.excluded_apps_edit.setFixedHeight(78)
        self.excluded_apps_edit.setTabChangesFocus(True)
        form.addRow("Excluded applications", self.excluded_apps_edit)
        self.excluded_windows_edit = QPlainTextEdit()
        self.excluded_windows_edit.setPlaceholderText("One window-title pattern per line")
        self.excluded_windows_edit.setFixedHeight(78)
        self.excluded_windows_edit.setTabChangesFocus(True)
        form.addRow("Excluded window patterns", self.excluded_windows_edit)
        return box

    def _build_consent_group(self) -> QGroupBox:
        box = QGroupBox("Capture consent")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(14, 18, 14, 12)
        layout.setSpacing(8)
        state_row = QHBoxLayout()
        state_row.addWidget(QLabel("Consent state:"))
        self.consent_label = QLabel("Checking…")
        self.consent_label.setObjectName("ConsentState")
        state_row.addWidget(self.consent_label)
        state_row.addStretch(1)
        layout.addLayout(state_row)
        explanation = QLabel(
            "Screenshots and OCR text are stored locally in your data directory. "
            "To make snapshots searchable, a downscaled copy of each screenshot and "
            "its OCR text are sent to the configured embedding server. Grant consent "
            "only if you understand and accept that transfer."
        )
        explanation.setWordWrap(True)
        explanation.setProperty("muted", True)
        layout.addWidget(explanation)
        self.consent_note = QLabel(
            "The background service must be running to change consent."
        )
        self.consent_note.setWordWrap(True)
        self.consent_note.setProperty("muted", True)
        layout.addWidget(self.consent_note)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.grant_button = QPushButton("Grant consent")
        self.grant_button.setProperty("primary", True)
        self.grant_button.clicked.connect(self._grant_consent)
        self.revoke_button = QPushButton("Revoke consent")
        self.revoke_button.setProperty("danger", True)
        self.revoke_button.clicked.connect(self._revoke_consent)
        buttons.addWidget(self.grant_button)
        buttons.addWidget(self.revoke_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        return box

    @staticmethod
    def _hint(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("SectionHint")
        label.setWordWrap(True)
        return label

    # -- model <-> widgets ----------------------------------------------
    def _load_from_config(self, config: AppConfig) -> None:
        capture = config.capture
        ocr = config.ocr
        embedding = config.embedding
        storage = config.storage
        privacy = config.privacy

        self.capture_enabled.setChecked(capture.enabled)
        self.interval_spin.setValue(float(capture.interval_seconds))
        index = self.backend_combo.findData(capture.backend)
        if index < 0:
            self.backend_combo.addItem(capture.backend, capture.backend)
            index = self.backend_combo.count() - 1
        self.backend_combo.setCurrentIndex(index)
        self.monitors_edit.setText(", ".join(capture.monitors))

        self.ocr_enabled.setChecked(ocr.enabled)
        self.languages_edit.setText(", ".join(ocr.languages))
        self.confidence_spin.setValue(float(ocr.min_confidence))

        self.base_url_edit.setText(embedding.base_url)
        self.api_key_env_edit.setText(embedding.api_key_env)
        self.model_edit.setText(embedding.model)
        self.timeout_spin.setValue(float(embedding.timeout_seconds))
        self.concurrency_spin.setValue(int(embedding.concurrency))
        self.max_pixels_spin.setValue(int(embedding.max_image_pixels))

        self.retention_spin.setValue(int(storage.retention_days))
        self.quota_spin.setValue(float(storage.quota_gb))
        self.data_dir_edit.setText(str(config.data_path()))
        self.excluded_apps_edit.setPlainText("\n".join(privacy.excluded_applications))
        self.excluded_windows_edit.setPlainText(
            "\n".join(privacy.excluded_window_patterns)
        )
        target = (
            Path(self._config_path).expanduser()
            if self._config_path
            else default_config_path()
        )
        self._path_label.setText(f"Config file: {target}")

    def _collect_config(self) -> AppConfig:
        base_url = self.base_url_edit.text().strip()
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Embedding base URL must be an http:// or https:// URL.")
        model = self.model_edit.text().strip()
        if not model:
            raise ValueError("Embedding model must not be empty.")
        api_key_env = self.api_key_env_edit.text().strip()
        if not _ENV_NAME.match(api_key_env):
            raise ValueError(
                "API key environment variable must be a valid variable name "
                "(letters, digits, underscore; cannot start with a digit)."
            )
        languages = [
            item.strip() for item in self.languages_edit.text().split(",") if item.strip()
        ]
        if self.ocr_enabled.isChecked() and not languages:
            raise ValueError("OCR is enabled but no OCR languages are configured.")
        monitors = [
            item.strip() for item in self.monitors_edit.text().split(",") if item.strip()
        ]
        excluded_apps = [
            line.strip()
            for line in self.excluded_apps_edit.toPlainText().splitlines()
            if line.strip()
        ]
        excluded_windows = [
            line.strip()
            for line in self.excluded_windows_edit.toPlainText().splitlines()
            if line.strip()
        ]

        raw = self._config.model_dump(mode="python")
        raw["capture"].update(
            {
                "enabled": self.capture_enabled.isChecked(),
                "backend": self.backend_combo.currentData(),
                "interval_seconds": float(self.interval_spin.value()),
                "monitors": monitors,
            }
        )
        raw["ocr"].update(
            {
                "enabled": self.ocr_enabled.isChecked(),
                "languages": languages,
                "min_confidence": float(self.confidence_spin.value()),
            }
        )
        raw["embedding"].update(
            {
                "base_url": base_url,
                "api_key_env": api_key_env,
                "model": model,
                "timeout_seconds": float(self.timeout_spin.value()),
                "concurrency": int(self.concurrency_spin.value()),
                "max_image_pixels": int(self.max_pixels_spin.value()),
            }
        )
        raw["storage"].update(
            {
                "retention_days": int(self.retention_spin.value()),
                "quota_gb": float(self.quota_spin.value()),
            }
        )
        raw["privacy"].update(
            {
                "excluded_applications": excluded_apps,
                "excluded_window_patterns": excluded_windows,
            }
        )
        return AppConfig.model_validate(raw)

    # -- lifecycle / service state --------------------------------------
    def activate(self) -> None:
        self._load_consent()

    def set_service_running(self, running: bool) -> None:
        was_running = self._service_running
        self._service_running = running
        self.consent_note.setVisible(not running)
        self._update_consent_buttons()
        if running and not was_running:
            self._load_consent()

    # -- embedding test --------------------------------------------------
    def test_connection(self) -> None:
        if self._testing:
            return
        try:
            self._collect_config()
        except Exception as exc:  # pydantic validation and explicit checks
            QMessageBox.warning(self, "Invalid settings", str(exc))
            return
        self._testing = True
        self.test_button.setEnabled(False)
        self.test_button.setText("Testing…")
        self.test_result.setText("Contacting the embedding server…")
        set_dynamic_property(self.test_result, "state", "muted")

        def done(report: EmbeddingReport) -> None:
            self._testing = False
            self.test_button.setEnabled(True)
            self.test_button.setText("Test connection")
            if report.healthy and not report.error:
                dimension = f" · {report.dimension} dimensions" if report.dimension else ""
                self.test_result.setText(f"Online · {report.model}{dimension}")
                self.test_result.setToolTip(report.base_url)
                set_dynamic_property(self.test_result, "state", "ok")
            elif report.healthy:
                self.test_result.setText(f"Health check passed, embedding failed · {report.error}")
                self.test_result.setToolTip(report.base_url)
                set_dynamic_property(self.test_result, "state", "error")
            else:
                detail = report.error or "the server did not respond to the health check"
                self.test_result.setText(f"Offline · {detail}")
                self.test_result.setToolTip(report.base_url)
                set_dynamic_property(self.test_result, "state", "error")
            self.embedding_checked.emit(bool(report.healthy and not report.error))

        def failed(error: BaseException) -> None:
            self._testing = False
            self.test_button.setEnabled(True)
            self.test_button.setText("Test connection")
            self.test_result.setText(f"Test failed · {error}")
            set_dynamic_property(self.test_result, "state", "error")

        self._bridge.submit_coro(
            self._backend.test_embedding,
            on_result=done,
            on_error=failed,
            label="embedding connection test",
        )

    # -- save ------------------------------------------------------------
    def save(self) -> None:
        if self._saving:
            return
        try:
            new_config = self._collect_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid settings", str(exc))
            return
        except Exception as exc:  # pydantic ValidationError and similar
            QMessageBox.warning(self, "Invalid settings", f"{type(exc).__name__}: {exc}")
            return

        target = (
            Path(self._config_path).expanduser()
            if self._config_path
            else default_config_path()
        )
        try:
            payload = config_to_yaml(new_config)
        except Exception as exc:  # pragma: no cover - serialization guard
            QMessageBox.critical(
                self, "Could not save settings", f"Cannot serialize configuration:\n\n{exc}"
            )
            return

        self._saving = True
        self.save_button.setEnabled(False)
        self.save_button.setText("Saving…")

        def done(_result: object) -> None:
            self._saving = False
            self.save_button.setEnabled(True)
            self.save_button.setText("Save settings")
            self._config = new_config
            self._config_path = str(target)
            self._path_label.setText(f"Config file: {target}")
            self.data_dir_edit.setText(str(new_config.data_path()))
            logger.info("configuration saved to %s", target)
            QMessageBox.information(
                self,
                "Settings saved",
                f"Configuration written to:\n{target}\n\n"
                "The background service must be restarted for these changes to take "
                "effect. Use the Service menu or the system tray to stop and start it.",
            )

        def failed(error: BaseException) -> None:
            self._saving = False
            self.save_button.setEnabled(True)
            self.save_button.setText("Save settings")
            logger.error("cannot write configuration: %s", error)
            QMessageBox.critical(
                self, "Could not save settings", f"Cannot write {target}:\n\n{error}"
            )

        try:
            submitted = self._bridge.submit_blocking(
                lambda: self._write_config(target, payload),
                on_result=done,
                on_error=failed,
                label="save configuration",
            )
        except RuntimeError:
            submitted = None
        if submitted is None:
            self._saving = False
            self.save_button.setEnabled(True)
            self.save_button.setText("Save settings")
            QMessageBox.warning(
                self, "Cannot save settings", "The UI is shutting down."
            )

    @staticmethod
    def _write_config(target: Path, payload: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.parent.chmod(0o700)
        except OSError:
            pass
        fd, temporary = tempfile.mkstemp(
            prefix=".recall-config-", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
            os.chmod(target, 0o600)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    # -- consent ---------------------------------------------------------
    def _load_consent(self) -> None:
        def done(granted: bool) -> None:
            self._consent_state = bool(granted)
            self._update_consent_ui()

        def failed(error: BaseException) -> None:
            self._consent_state = None
            self._update_consent_ui()
            logger.warning("cannot read consent state: %s", error)

        self._bridge.submit_coro(
            self._backend.consent_granted,
            on_result=done,
            on_error=failed,
            label="read consent state",
        )

    def _update_consent_ui(self) -> None:
        state = self._consent_state
        if state is True:
            self.consent_label.setText("Granted")
            set_dynamic_property(self.consent_label, "granted", "true")
        elif state is False:
            self.consent_label.setText("Not granted")
            set_dynamic_property(self.consent_label, "granted", "false")
        else:
            self.consent_label.setText("Unavailable")
            set_dynamic_property(self.consent_label, "granted", "unknown")
        self._update_consent_buttons()

    def _update_consent_buttons(self) -> None:
        enabled = self._service_running and not self._consent_busy
        self.grant_button.setEnabled(enabled and self._consent_state is not True)
        self.revoke_button.setEnabled(enabled and self._consent_state is not False)
        if not self._service_running:
            self.grant_button.setToolTip(
                "Start the background service to change consent."
            )
            self.revoke_button.setToolTip(
                "Start the background service to change consent."
            )
        else:
            self.grant_button.setToolTip("")
            self.revoke_button.setToolTip("")

    def _grant_consent(self) -> None:
        url = self.base_url_edit.text().strip() or self._config.embedding.base_url
        answer = QMessageBox.question(
            self,
            "Grant capture consent",
            "Grant consent to capture and store screenshots locally?\n\n"
            "• Screenshots and OCR text are stored only on this device.\n"
            "• To make snapshots searchable, a downscaled copy of each screenshot "
            "and its OCR text are sent to the configured embedding server:\n"
            f"{url}\n\n"
            "You can revoke consent at any time.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._change_consent(True)

    def _revoke_consent(self) -> None:
        answer = QMessageBox.question(
            self,
            "Revoke capture consent",
            "Revoke consent?\n\n"
            "Screen capture stops immediately and no new screenshots will be "
            "recorded. Existing snapshots remain stored locally until you delete "
            "them or retention removes them.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._change_consent(False)

    def _change_consent(self, granted: bool) -> None:
        if not self._service_running:
            QMessageBox.information(
                self,
                "Background service required",
                "Start the background service before changing consent.",
            )
            return
        self._consent_busy = True
        self._update_consent_buttons()

        def done(state: bool) -> None:
            self._consent_busy = False
            self._consent_state = bool(state)
            self._update_consent_ui()
            self.consent_changed.emit(self._consent_state)

        def failed(error: BaseException) -> None:
            self._consent_busy = False
            self._update_consent_buttons()
            if isinstance(error, ServiceOfflineError):
                QMessageBox.information(
                    self, "Background service required", str(error)
                )
            else:
                QMessageBox.critical(
                    self, "Could not update consent", f"{error}"
                )

        self._bridge.submit_coro(
            lambda: self._backend.set_consent(granted),
            on_result=done,
            on_error=failed,
            label="update consent",
        )
