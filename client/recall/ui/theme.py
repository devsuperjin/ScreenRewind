"""Light/dark adaptive palette and stylesheet for the Recall desktop UI."""

from __future__ import annotations

import logging
from string import Template

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

logger = logging.getLogger(__name__)

_DARK = {
    "bg": "#0f1217",
    "sidebar": "#151922",
    "surface": "#1a1f29",
    "surface_alt": "#222836",
    "input": "#10141b",
    "border": "#2c3442",
    "border_strong": "#3a4557",
    "text": "#e7ebf3",
    "muted": "#98a3b6",
    "accent": "#6c9dff",
    "accent_hover": "#8bb3ff",
    "accent_text": "#08101f",
    "selection": "#273752",
    "danger": "#ef6b6b",
    "danger_hover": "#f58d8d",
    "warning_bg": "#2a2318",
    "warning_border": "#5c4a24",
    "warning_text": "#f0c674",
    "success": "#67d391",
}

_LIGHT = {
    "bg": "#f3f5f9",
    "sidebar": "#ffffff",
    "surface": "#ffffff",
    "surface_alt": "#edf1f7",
    "input": "#ffffff",
    "border": "#d9e0ea",
    "border_strong": "#c3ccda",
    "text": "#1a2230",
    "muted": "#667288",
    "accent": "#2f6bed",
    "accent_hover": "#1f5ad9",
    "accent_text": "#ffffff",
    "selection": "#dbe6fd",
    "danger": "#cf3f3f",
    "danger_hover": "#b93232",
    "warning_bg": "#fff6e2",
    "warning_border": "#ecd39a",
    "warning_text": "#8a5b00",
    "success": "#1f8a52",
}

_STYLESHEET = Template(
    """
QWidget {
    color: $text;
}
QMainWindow, QDialog, QWidget#Page, QWidget#Content {
    background-color: $bg;
}
QFrame#Sidebar {
    background-color: $sidebar;
    border-right: 1px solid $border;
}
QLabel#AppTitle {
    font-size: 21px;
    font-weight: 700;
    color: $text;
}
QLabel#AppSubtitle {
    color: $muted;
    font-size: 11px;
}
QLabel#PageTitle {
    font-size: 21px;
    font-weight: 600;
    color: $text;
}
QLabel#PageSubtitle {
    color: $muted;
    font-size: 12px;
}
QLabel[muted="true"] {
    color: $muted;
}
QLabel#CardTitle {
    font-weight: 600;
    color: $text;
}
QLabel#CardSnippet {
    color: $muted;
}
QLabel#MetaStrong {
    color: $text;
    font-weight: 600;
}
QLabel#Chip {
    background-color: $surface_alt;
    color: $muted;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 1px 8px;
    font-size: 11px;
}
QLabel#Similarity {
    color: $accent;
    font-weight: 600;
    font-size: 12px;
}
QLabel#Thumb {
    background-color: $input;
    border: 1px solid $border;
    border-radius: 8px;
    color: $muted;
    font-size: 11px;
}
QLabel#StateTitle {
    font-size: 16px;
    font-weight: 600;
    color: $text;
}
QLabel#StateBody {
    color: $muted;
    font-size: 12px;
}
QLabel#StateBody[severity="error"] {
    color: $danger;
}
QLabel#TestResult[state="ok"] {
    color: $success;
}
QLabel#TestResult[state="error"] {
    color: $danger;
}
QLabel#TestResult[state="muted"] {
    color: $muted;
}
QLabel#ConsentState {
    font-weight: 600;
}
QLabel#ConsentState[granted="true"] {
    color: $success;
}
QLabel#ConsentState[granted="false"] {
    color: $warning_text;
}
QLabel#SectionHint {
    color: $muted;
    font-size: 11px;
}
QFrame#Card {
    background-color: $surface;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#Card:hover {
    border-color: $border_strong;
}
QFrame#Card[selected="true"] {
    border-color: $accent;
}
QFrame#Banner {
    background-color: $warning_bg;
    border: 1px solid $warning_border;
    border-radius: 9px;
}
QLabel#BannerTitle {
    color: $warning_text;
    font-weight: 600;
}
QLabel#BannerBody {
    color: $warning_text;
    font-size: 11px;
}
QGroupBox {
    background-color: $surface;
    border: 1px solid $border;
    border-radius: 10px;
    margin-top: 16px;
    padding: 18px 14px 14px 14px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 13px;
    padding: 0 5px;
    color: $text;
}
QScrollArea {
    background: transparent;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: $border_strong;
    border-radius: 5px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: $muted;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: $border_strong;
    border-radius: 5px;
    min-width: 28px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}
QPushButton {
    background-color: $surface_alt;
    color: $text;
    border: 1px solid $border;
    border-radius: 7px;
    padding: 6px 14px;
    min-height: 20px;
}
QPushButton:hover {
    background-color: $selection;
    border-color: $border_strong;
}
QPushButton:pressed {
    background-color: $border;
}
QPushButton:disabled {
    color: $muted;
    background-color: $surface;
    border-color: $border;
}
QPushButton[primary="true"] {
    background-color: $accent;
    color: $accent_text;
    border: 1px solid $accent;
    font-weight: 600;
}
QPushButton[primary="true"]:hover {
    background-color: $accent_hover;
    border-color: $accent_hover;
}
QPushButton[primary="true"]:disabled {
    background-color: $surface_alt;
    color: $muted;
    border-color: $border;
}
QPushButton[danger="true"] {
    background-color: transparent;
    color: $danger;
    border: 1px solid $border;
}
QPushButton[danger="true"]:hover {
    color: $danger_hover;
    border-color: $danger;
}
QPushButton[flat="true"] {
    background: transparent;
    border: 1px solid transparent;
    padding: 5px 9px;
}
QPushButton[flat="true"]:hover {
    background-color: $surface_alt;
    border-color: $border;
}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QDateEdit,
QDateTimeEdit, QComboBox {
    background-color: $input;
    color: $text;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: $accent;
    selection-color: $accent_text;
}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QDateEdit:focus, QDateTimeEdit:focus, QComboBox:focus {
    border: 1px solid $accent;
}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled,
QDoubleSpinBox:disabled, QDateEdit:disabled, QDateTimeEdit:disabled,
QComboBox:disabled {
    color: $muted;
    background-color: $surface_alt;
}
QLineEdit[readOnly="true"] {
    color: $muted;
    background-color: $surface_alt;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: $surface;
    color: $text;
    border: 1px solid $border;
    selection-background-color: $selection;
    selection-color: $text;
    outline: 0;
}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    width: 16px;
    background-color: $surface_alt;
    border-left: 1px solid $border;
}
QSpinBox::up-button {
    border-top-right-radius: 6px;
}
QSpinBox::down-button {
    border-bottom-right-radius: 6px;
}
QDateEdit::drop-down, QDateTimeEdit::drop-down {
    border: none;
    width: 20px;
}
QCheckBox {
    spacing: 8px;
    color: $text;
}
QListWidget#Nav {
    background: transparent;
    border: none;
    outline: 0;
}
QListWidget#Nav::item {
    color: $muted;
    padding: 10px 12px;
    border-radius: 8px;
    margin: 2px 8px;
}
QListWidget#Nav::item:hover {
    background-color: $surface_alt;
    color: $text;
}
QListWidget#Nav::item:selected {
    background-color: $selection;
    color: $text;
    font-weight: 600;
}
QProgressBar {
    background-color: $surface_alt;
    border: none;
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
}
QProgressBar::chunk {
    background-color: $accent;
    border-radius: 3px;
}
QStatusBar {
    background-color: $sidebar;
    border-top: 1px solid $border;
    color: $muted;
}
QStatusBar::item {
    border: none;
}
QStatusBar QLabel {
    color: $muted;
    padding: 0 9px;
    font-size: 11px;
}
QSplitter::handle {
    background-color: $border;
}
QSplitter::handle:horizontal {
    width: 1px;
}
QSplitter::handle:vertical {
    height: 1px;
}
QMenu {
    background-color: $surface;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item {
    padding: 6px 22px 6px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: $selection;
}
QMenu::item:disabled {
    color: $muted;
}
QMenu::separator {
    height: 1px;
    background: $border;
    margin: 5px 8px;
}
QToolTip {
    background-color: $surface;
    color: $text;
    border: 1px solid $border;
    padding: 4px 7px;
}
QGraphicsView {
    background-color: $input;
    border: 1px solid $border;
    border-radius: 8px;
}
"""
)


def _is_dark(app: QApplication) -> bool:
    hints = app.styleHints()
    try:
        scheme = hints.colorScheme()
    except AttributeError:  # pragma: no cover - Qt < 6.5
        scheme = None
    if scheme == Qt.ColorScheme.Dark:
        return True
    if scheme == Qt.ColorScheme.Light:
        return False
    return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


def _apply_palette(app: QApplication, colors: dict[str, str]) -> None:
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: "bg",
        QPalette.ColorRole.WindowText: "text",
        QPalette.ColorRole.Base: "input",
        QPalette.ColorRole.AlternateBase: "surface_alt",
        QPalette.ColorRole.Text: "text",
        QPalette.ColorRole.Button: "surface",
        QPalette.ColorRole.ButtonText: "text",
        QPalette.ColorRole.Highlight: "accent",
        QPalette.ColorRole.HighlightedText: "accent_text",
        QPalette.ColorRole.ToolTipBase: "surface",
        QPalette.ColorRole.ToolTipText: "text",
        QPalette.ColorRole.PlaceholderText: "muted",
        QPalette.ColorRole.Link: "accent",
    }
    for role, key in roles.items():
        palette.setColor(role, QColor(colors[key]))
    app.setPalette(palette)


def _pick_font() -> QFont:
    families = set(QFontDatabase.families())
    for name in ("Inter", "Noto Sans", "Cantarell", "DejaVu Sans"):
        if name in families:
            font = QFont(name)
            font.setPointSize(10)
            return font
    font = QFont()
    font.setPointSize(10)
    return font


def _apply(app: QApplication) -> None:
    colors = _DARK if _is_dark(app) else _LIGHT
    _apply_palette(app, colors)
    app.setFont(_pick_font())
    app.setStyleSheet(_STYLESHEET.substitute(colors))


def apply_theme(app: QApplication) -> None:
    """Apply the Fusion style plus an adaptive palette and stylesheet."""
    app.setStyle("Fusion")
    _apply(app)
    hints = app.styleHints()
    if not getattr(app, "_recall_theme_connected", False):
        changed = getattr(hints, "colorSchemeChanged", None)
        if changed is not None:
            changed.connect(lambda *_: _apply(app))
        app._recall_theme_connected = True  # type: ignore[attr-defined]
    logger.debug("Recall UI theme applied (dark=%s)", _is_dark(app))
