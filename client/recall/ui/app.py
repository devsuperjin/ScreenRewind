"""Desktop entry point: ``recall ui`` -> :func:`main`."""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from recall.config import AppConfig
from recall.ui.main_window import MainWindow
from recall.ui.system_tray import app_icon, create_tray
from recall.ui.theme import apply_theme
from recall.utils.logging import setup_logging
from recall.utils.paths import log_path

logger = logging.getLogger(__name__)


def main(config: AppConfig, config_path: str | None = None) -> int:
    """Start the Recall desktop UI and return the Qt exit code."""
    try:
        setup_logging("INFO", log_file=log_path())
    except OSError:  # pragma: no cover - unwritable state directory
        setup_logging("INFO")

    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0] if sys.argv else "recall-ui"])
    app.setApplicationName("Recall")
    app.setApplicationDisplayName("Recall")
    app.setOrganizationName("Recall")
    app.setDesktopFileName("recall")
    app.setQuitOnLastWindowClosed(True)
    apply_theme(app)
    app.setWindowIcon(app_icon())

    try:
        window = MainWindow(config, config_path=config_path)
    except Exception as exc:  # noqa: BLE001 - reported to the user
        logger.exception("could not create the main window")
        QMessageBox.critical(
            None,
            "Recall",
            f"Could not start the Recall UI:\n\n{type(exc).__name__}: {exc}",
        )
        return 1

    tray = create_tray(window)
    window.attach_tray(tray)
    window.show()
    # The daemon/CLI may launch us from a background process; ask the compositor
    # to focus the window so the recording control is immediately visible.
    window.raise_()
    window.activateWindow()
    try:
        return int(app.exec())
    finally:
        window.shutdown()


if __name__ == "__main__":  # pragma: no cover - convenience for direct runs
    from recall.config import load_config

    raise SystemExit(main(load_config()))
