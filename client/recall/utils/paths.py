"""XDG Base Directory helpers. All user data lives under XDG paths."""

from __future__ import annotations

import os
from pathlib import Path

APP = "recall"


def _xdg(env: str, default: str) -> Path:
    value = os.environ.get(env)
    if value:
        return Path(value).expanduser()
    return Path.home() / default


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / APP


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / APP


def state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state") / APP


def cache_dir() -> Path:
    return _xdg("XDG_CACHE_HOME", ".cache") / APP


def runtime_dir() -> Path:
    """Per-user runtime directory for IPC sockets (never shared)."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base and Path(base).is_dir():
        return Path(base) / APP
    return state_dir() / "run"


def default_config_path() -> Path:
    return config_dir() / "config.yaml"


def socket_path() -> Path:
    return runtime_dir() / "recall.sock"


def pid_path() -> Path:
    return runtime_dir() / "recall.pid"


def log_path() -> Path:
    return state_dir() / "logs" / "recall.log"
