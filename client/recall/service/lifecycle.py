"""Start/stop/status of the background daemon (no UI required)."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from recall.service.ipc import IPCClient, IPCError, IPCUnavailable
from recall.utils.paths import pid_path, socket_path


def _client() -> IPCClient:
    return IPCClient(socket_path(), timeout=60.0)


def is_running() -> bool:
    return socket_path().exists() and _pid_alive(read_pid())


def read_pid() -> int | None:
    try:
        return int(pid_path().read_text().strip())
    except (OSError, ValueError):
        return None


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover
        return True
    return True


def status() -> dict:
    if not socket_path().exists():
        return {"running": False}
    try:
        payload = _client().call_sync("status")
        payload["running"] = True
        return payload
    except (IPCUnavailable, IPCError, OSError):
        return {"running": False, "pid": read_pid()}


def start(*, config_path: str | None = None, wait_seconds: float = 15.0) -> dict:
    if is_running():
        return {"started": False, "reason": "already-running", **status()}
    # Clear a stale socket/pid file.
    for path in (socket_path(), pid_path()):
        try:
            path.unlink()
        except OSError:
            pass
    socket_path().parent.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-m", "recall"]
    if config_path:
        args += ["--config", config_path]
    args += ["service", "_daemon"]
    log_file = socket_path().parent / "daemon.log"
    with open(log_file, "ab") as log:
        process = subprocess.Popen(
            args,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return {"started": False, "reason": "daemon-exited",
                    "exit_code": process.returncode, "log": str(log_file)}
        if socket_path().exists():
            try:
                payload = _client().call_sync("status")
                return {"started": True, "pid": process.pid, "status": payload}
            except (IPCUnavailable, IPCError, OSError):
                pass
        time.sleep(0.2)
    return {"started": False, "reason": "timeout", "pid": process.pid}


def stop(*, wait_seconds: float = 10.0) -> dict:
    pid = read_pid()
    stopped = False
    if socket_path().exists():
        try:
            _client().call_sync("shutdown")
            stopped = True
        except (IPCUnavailable, IPCError, OSError):
            stopped = False
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if not _pid_alive(read_pid()):
            break
        time.sleep(0.1)
    if _pid_alive(read_pid()):
        try:
            os.kill(pid, signal.SIGTERM)  # type: ignore[arg-type]
            stopped = True
        except (TypeError, ProcessLookupError, PermissionError):
            pass
        time.sleep(0.5)
    for path in (socket_path(), pid_path()):
        try:
            path.unlink()
        except OSError:
            pass
    return {"stopped": stopped, "pid": pid}


def pause() -> dict:
    return _client().call_sync("pause")


def resume() -> dict:
    return _client().call_sync("resume")


def capture_now() -> dict:
    return _client().call_sync("capture_now")
