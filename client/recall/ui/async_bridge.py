"""Run blocking facade calls and asyncio coroutines away from the Qt main thread.

The bridge owns a single :class:`QThread` that runs one asyncio event loop for
the lifetime of the window.  Coroutines are submitted to that loop, while
blocking facade/IPC/lifecycle calls run in the loop's thread pool.  Results and
exceptions are delivered back to the GUI thread through a queued Qt signal, so
page callbacks always execute on the main thread and no I/O ever blocks it.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import logging
import queue
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

logger = logging.getLogger(__name__)

ResultCallback = Callable[[Any], None]
ErrorCallback = Callable[[BaseException], None]


@dataclass
class _Job:
    job_id: int
    label: str
    factory: Callable[[], Any]
    blocking: bool
    on_result: ResultCallback | None
    on_error: ErrorCallback | None
    task: "asyncio.Task[Any] | None" = field(default=None, repr=False)


@dataclass(frozen=True)
class _Completion:
    job: _Job
    result: Any = None
    error: BaseException | None = None
    cancelled: bool = False


class _Shutdown:
    def __init__(self, finalizer: Callable[[], Awaitable[Any] | Any] | None) -> None:
        self.finalizer = finalizer


class _LoopRunner(QObject):
    """Lives in the worker thread and drives its asyncio loop."""

    completed = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._commands: "queue.Queue[object]" = queue.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._shutdown_started = False

    # -- called from the GUI thread --------------------------------------
    def submit(self, job: _Job) -> None:
        self._commands.put(job)
        self._wake()

    def request_shutdown(
        self, finalizer: Callable[[], Awaitable[Any] | Any] | None
    ) -> None:
        self._commands.put(_Shutdown(finalizer))
        self._wake()

    def _wake(self) -> None:
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._drain)
        except RuntimeError:  # loop already closed
            pass

    # -- worker thread ---------------------------------------------------
    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        loop.call_soon(self._drain)
        try:
            loop.run_forever()
        finally:
            pending = [task for task in self._tasks if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                try:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                except Exception:  # pragma: no cover - defensive cleanup
                    logger.exception("error while cancelling UI tasks")
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:  # pragma: no cover - defensive cleanup
                logger.exception("error while closing the UI event loop")
            loop.close()
            asyncio.set_event_loop(None)
            self._loop = None

    def _drain(self) -> None:
        while True:
            try:
                item = self._commands.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _Shutdown):
                self._start_shutdown(item.finalizer)
                return
            if isinstance(item, _Job):
                self._start_job(item)

    def _start_job(self, job: _Job) -> None:
        try:
            if job.blocking:
                task = asyncio.ensure_future(self._run_blocking(job))
            else:
                value = job.factory()
                if inspect.isawaitable(value):
                    task = asyncio.ensure_future(value)
                else:
                    self.completed.emit(_Completion(job, result=value))
                    return
        except BaseException as exc:  # noqa: BLE001 - reported to the UI
            self.completed.emit(_Completion(job, error=exc))
            return
        job.task = task
        self._tasks.add(task)
        task.add_done_callback(lambda done, current=job: self._on_done(current, done))

    async def _run_blocking(self, job: _Job) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, job.factory)

    def _on_done(self, job: _Job, task: "asyncio.Task[Any]") -> None:
        self._tasks.discard(task)
        if task.cancelled():
            self.completed.emit(_Completion(job, cancelled=True))
            return
        try:
            result = task.result()
        except BaseException as exc:  # noqa: BLE001 - reported to the UI
            self.completed.emit(_Completion(job, error=exc))
        else:
            self.completed.emit(_Completion(job, result=result))

    def _start_shutdown(
        self, finalizer: Callable[[], Awaitable[Any] | Any] | None
    ) -> None:
        if self._shutdown_started:
            return
        self._shutdown_started = True
        task = asyncio.ensure_future(self._shutdown(finalizer))
        self._tasks.add(task)

    async def _shutdown(
        self, finalizer: Callable[[], Awaitable[Any] | Any] | None
    ) -> None:
        current = asyncio.current_task()
        pending = [
            task
            for task in self._tasks
            if task is not current and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True), timeout=3.0
                )
            except asyncio.TimeoutError:  # pragma: no cover - slow disk/network
                logger.warning("timed out cancelling %d UI task(s)", len(pending))
        if finalizer is not None:
            try:
                result = finalizer()
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=4.0)
            except asyncio.TimeoutError:  # pragma: no cover - slow shutdown
                logger.warning("UI backend shutdown timed out")
            except Exception:  # pragma: no cover - shutdown must continue
                logger.exception("UI backend shutdown failed")
        loop = self._loop
        if loop is not None:
            loop.call_soon(loop.stop)


class AsyncBridge(QObject):
    """Submit coroutines/blocking callables and receive results on the GUI thread."""

    unhandled_error = Signal(str, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._runner = _LoopRunner()
        self._thread = QThread(self)
        self._thread.setObjectName("recall-ui-async")
        self._runner.moveToThread(self._thread)
        self._thread.started.connect(self._runner.run)
        self._runner.completed.connect(self._on_completion)
        self._jobs: dict[int, _Job] = {}
        self._ids = itertools.count(1)
        self._started = False
        self._closing = False

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._started or self._closing:
            return
        self._started = True
        self._thread.start()

    def shutdown(
        self, finalizer: Callable[[], Awaitable[Any] | Any] | None = None
    ) -> None:
        """Cancel outstanding work, run ``finalizer`` in the loop, stop the thread."""
        if self._closing:
            return
        self._closing = True
        if not self._started:
            return
        logger.debug("shutting down async bridge")
        self._runner.request_shutdown(finalizer)
        # The worker's asyncio loop runs inside a slot; QThread's own event
        # loop is still alive after that slot returns, so ask it to quit.
        self._thread.quit()
        # QThread.wait() holds the GIL in PySide6, which would prevent the
        # worker from running its loop.stop callback.  Sleep instead: it
        # releases the GIL so the worker can finish, and this only happens on
        # window close.
        deadline = time.monotonic() + 9.0
        while self._thread.isRunning() and time.monotonic() < deadline:
            time.sleep(0.005)
        if self._thread.isRunning():  # pragma: no cover - defensive
            logger.error("async bridge thread did not stop within 9 s")
        self._jobs.clear()

    # -- submission ------------------------------------------------------
    def submit_coro(
        self,
        factory: Callable[[], Awaitable[Any]],
        *,
        on_result: ResultCallback | None = None,
        on_error: ErrorCallback | None = None,
        label: str = "coroutine",
    ) -> int | None:
        """Run ``factory()`` (a coroutine) in the worker event loop."""
        return self._submit(factory, blocking=False, on_result=on_result,
                            on_error=on_error, label=label)

    def submit_blocking(
        self,
        factory: Callable[[], Any],
        *,
        on_result: ResultCallback | None = None,
        on_error: ErrorCallback | None = None,
        label: str = "blocking task",
    ) -> int | None:
        """Run ``factory()`` in the worker loop's thread pool."""
        return self._submit(factory, blocking=True, on_result=on_result,
                            on_error=on_error, label=label)

    def _submit(
        self,
        factory: Callable[[], Any],
        *,
        blocking: bool,
        on_result: ResultCallback | None,
        on_error: ErrorCallback | None,
        label: str,
    ) -> int | None:
        if self._closing:
            logger.debug("ignoring %s submission after shutdown", label)
            return None
        self.start()
        job_id = next(self._ids)
        job = _Job(
            job_id=job_id,
            label=label,
            factory=factory,
            blocking=blocking,
            on_result=on_result,
            on_error=on_error,
        )
        self._jobs[job_id] = job
        self._runner.submit(job)
        return job_id

    # -- result delivery -------------------------------------------------
    def _on_completion(self, completion: _Completion) -> None:
        job = self._jobs.pop(completion.job.job_id, None)
        if job is None or self._closing:
            return
        if completion.cancelled:
            logger.debug("UI task cancelled: %s", job.label)
            return
        if completion.error is not None:
            error = completion.error
            logger.error(
                "UI task failed (%s): %s: %s",
                job.label,
                type(error).__name__,
                error,
                exc_info=error if isinstance(error, Exception) else None,
            )
            if job.on_error is not None:
                try:
                    job.on_error(error)
                except Exception:  # pragma: no cover - UI callback bug
                    logger.exception("UI error callback failed for %s", job.label)
            else:
                self.unhandled_error.emit(
                    job.label, f"{type(error).__name__}: {error}"
                )
            return
        if job.on_result is not None:
            try:
                job.on_result(completion.result)
            except Exception:  # pragma: no cover - UI callback bug
                logger.exception("UI result callback failed for %s", job.label)
