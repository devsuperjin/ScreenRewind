"""Headless smoke test for the Recall desktop UI.

Constructs the real main window (which builds every page and connects the
async bridge) against a temporary config/data directory, then closes it again.
No display server, daemon or embedding server is required.
"""

from __future__ import annotations

import os

# Must be set before Qt creates a QGuiApplication.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_constructs_and_closes(tmp_path, monkeypatch, qapp):
    # Isolate IPC paths so a real background service on this machine is never
    # contacted, and XDG paths so nothing outside tmp_path is touched.
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    from PySide6.QtWidgets import QWidget

    from recall.config import AppConfig
    from recall.ui.main_window import MainWindow
    from recall.ui.search_page import SearchPage
    from recall.ui.settings_page import SettingsPage
    from recall.ui.timeline_page import TimelinePage

    config = AppConfig.model_validate(
        {
            "capture": {"enabled": False, "backend": "mock"},
            "storage": {"data_dir": str(tmp_path / "data"), "quota_gb": 1},
            # Port 9 is closed, keeping the optional embedding health probe
            # fast and offline if it happens to fire during the test.
            "embedding": {"base_url": "http://127.0.0.1:9/v1", "timeout_seconds": 1},
            "privacy": {"require_consent": True},
        }
    )
    config_path = str(tmp_path / "config.yaml")

    window = MainWindow(config, config_path=config_path)
    try:
        assert isinstance(window.search_page, SearchPage)
        assert isinstance(window.timeline_page, TimelinePage)
        assert isinstance(window.settings_page, SettingsPage)
        assert window.search_page is window._stack.widget(0)
        assert window.timeline_page is window._stack.widget(1)
        assert window.settings_page is window._stack.widget(2)
        assert isinstance(window._stack, QWidget)
        assert window.windowTitle().startswith("Recall")
    finally:
        window.close()

    assert window._shutdown_done is True
    window.deleteLater()
    qapp.processEvents()


def test_ui_entry_point_is_importable():
    from recall.ui.app import main

    assert callable(main)


def test_record_bar_reflects_recording_state(tmp_path, monkeypatch, qapp):
    """The prominent record control must match status: on/off/starting/offline."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    from recall.config import AppConfig
    from recall.ui.main_window import MainWindow

    config = AppConfig.model_validate({
        "capture": {"enabled": True, "backend": "mock"},
        "storage": {"data_dir": str(tmp_path / "data")},
        "embedding": {"base_url": "http://127.0.0.1:9/v1", "timeout_seconds": 1},
        "privacy": {"require_consent": True},
    })
    window = MainWindow(config, config_path=str(tmp_path / "config.yaml"))
    base = {
        "mode": "direct",
        "service_running": True,
        "consent_granted": True,
        "capture_enabled": True,
        "paused": False,
        "interval_seconds": 5,
        "backend": "wayland",
        "backend_state": "ready",
        "pending_tasks": 0,
        "tasks": {},
        "storage": {"snapshots": 0, "total_bytes": 0},
        "data_dir": str(tmp_path / "data"),
    }
    try:
        window._apply_status(dict(base))
        assert window._record_button.text() == "Stop recording"
        window._apply_status(dict(base, paused=True))
        assert window._record_button.text() == "Start recording"
        window._apply_status(dict(base, backend_state="starting"))
        assert window._record_button.text() == "Waiting…"
        window._apply_status(dict(base, consent_granted=False))
        assert window._record_button.text() == "Grant consent"
        window._apply_status(dict(base, service_running=False))
        assert window._record_button.text() == "Start service"
    finally:
        window.close()
