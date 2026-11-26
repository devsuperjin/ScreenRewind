"""Asyncio daemon: capture + embedding + IPC, decoupled from any UI."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

from recall.config import AppConfig, load_config
from recall.service.facade import Recall
from recall.service.ipc import IPCServer
from recall.utils.logging import setup_logging
from recall.utils.paths import log_path, pid_path, socket_path

logger = logging.getLogger(__name__)


async def run_daemon(config: AppConfig | None = None, *, socket: Path | None = None,
                     config_path: str | None = None) -> int:
    config = config or load_config(config_path)
    setup_logging(config.logging.level, log_file=log_path())
    sock_path = Path(socket) if socket else socket_path()

    facade = Recall(config)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # pragma: no cover
            pass

    pid = pid_path()
    pid.parent.mkdir(parents=True, exist_ok=True)
    pid.write_text(str(os.getpid()))
    try:
        pid.chmod(0o600)
    except OSError:  # pragma: no cover
        pass

    server = IPCServer(facade, sock_path, on_shutdown=stop_event.set)
    await server.start()
    workers: list[asyncio.Task] = []
    try:
        if not facade.consent_granted():
            logger.warning("capture consent not granted: capture stays paused")
        workers = await facade.start_workers(stop_event)
        logger.info("recall daemon started (pid=%s, socket=%s)", os.getpid(), sock_path)
        await stop_event.wait()
    finally:
        logger.info("recall daemon stopping")
        facade.capture.stop()
        facade.embedding_worker.stop()
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await server.stop()
        await facade.aclose()
        try:
            pid.unlink()
        except OSError:
            pass
    return 0


def main(config_path: str | None = None) -> int:
    try:
        return asyncio.run(run_daemon(config_path=config_path))
    except KeyboardInterrupt:  # pragma: no cover
        return 0
    except Exception:  # pragma: no cover - startup failure surface
        logging.getLogger(__name__).exception("daemon crashed")
        print("recall daemon failed to start; see log", file=sys.stderr)
        return 1
