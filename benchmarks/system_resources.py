"""System-resource benchmark for the Recall pipeline.

Two modes, detected automatically and always labelled in the JSON:

``daemon``
    A running Recall daemon is measured through ``/proc/<pid>`` and its IPC
    socket (CPU %, RSS, queue depth, failed tasks, storage growth). OCR and
    end-to-end indexing latencies are read from the daemon's SQLite database.
    A daemon does not expose capture latency, so that field stays ``null``.

``inprocess_mock_capture``
    No daemon is running, so a temporary in-process pipeline is started with
    the real :class:`recall.capture.service.CaptureService`, the real mock
    capture backend (synthetic screens), the real RapidOCR engine and a real
    embedding server if one is reachable. The temporary data directory is
    removed afterwards.

Run as::

    uv run python -m benchmarks.system_resources --duration 10
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sqlite3
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from benchmarks._common import (
    collect_gpu_metrics,
    environment_info,
    latency_summary,
    make_workdir,
    resolve_output,
    utc_iso,
    write_json,
)
from recall.capture.backends.mock import MockCaptureBackend
from recall.config import AppConfig, load_config
from recall.utils.paths import pid_path, socket_path

CLOCK_TICKS = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


# ---------------------------------------------------------------------------
# /proc helpers (no psutil dependency)
# ---------------------------------------------------------------------------
def _read_cpu_ticks(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        closing = raw.rfind(")")
        fields = raw[closing + 2:].split()
        return int(fields[11]) + int(fields[12])
    except (OSError, IndexError, ValueError):
        return None


def _read_rss_bytes(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            try:
                return int(line.split()[1]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def _read_threads(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("Threads:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _process_snapshot(pid: int) -> dict[str, Any]:
    return {
        "cpu_ticks": _read_cpu_ticks(pid),
        "rss_bytes": _read_rss_bytes(pid),
        "threads": _read_threads(pid),
    }


def _cpu_percent(previous_ticks: int | None, current_ticks: int | None,
                 elapsed_seconds: float) -> float | None:
    if previous_ticks is None or current_ticks is None or elapsed_seconds <= 0:
        return None
    return round(((current_ticks - previous_ticks) / CLOCK_TICKS) / elapsed_seconds * 100.0, 3)


def _directory_size(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for directory, _children, files in os.walk(root):
        for name in files:
            try:
                total += (Path(directory) / name).stat().st_size
            except OSError:
                continue
    return total


# ---------------------------------------------------------------------------
# daemon detection and SQLite metrics
# ---------------------------------------------------------------------------
def _detect_daemon() -> dict[str, Any]:
    info: dict[str, Any] = {"running": False, "pid": None, "reason": None,
                            "pid_path": str(pid_path()), "socket_path": str(socket_path())}
    pid_file = pid_path()
    if not pid_file.exists():
        info["reason"] = "no pid file"
        return info
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        info["reason"] = "unreadable pid file"
        return info
    if not Path(f"/proc/{pid}").exists():
        info["reason"] = f"stale pid file (process {pid} is gone)"
        return info
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode(
            "utf-8", "replace"
        )
    except OSError:
        cmdline = ""
    if "recall" not in cmdline.lower():
        info["reason"] = f"pid {pid} does not look like the Recall daemon"
        info["cmdline"] = cmdline
        return info
    info.update({"running": True, "pid": pid, "cmdline": cmdline.strip()})
    return info


def _read_db_metrics(db_path: Path, start_ms: int) -> dict[str, Any]:
    """Read OCR and end-to-end latency samples from a daemon/in-process DB."""
    metrics: dict[str, Any] = {
        "db_path": str(db_path),
        "available": False,
        "error": None,
        "ocr_latency_ms": [],
        "queue_latency_ms": [],
        "end_to_end_latency_ms": [],
        "failed_tasks": None,
    }
    if not db_path.exists():
        metrics["error"] = "metadata.db does not exist"
        return metrics
    connection = None
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        rows = connection.execute(
            "SELECT ocr_duration_ms FROM snapshots"
            " WHERE created_at_ms>=? AND ocr_duration_ms IS NOT NULL AND deleted=0",
            (start_ms,),
        ).fetchall()
        metrics["ocr_latency_ms"] = [round(float(row[0]), 4) for row in rows if row[0] is not None]
        rows = connection.execute(
            "SELECT et.updated_at_ms-et.created_at_ms, et.updated_at_ms-s.timestamp_ms"
            " FROM embedding_tasks et JOIN snapshots s ON s.id=et.snapshot_id"
            " WHERE et.state='DONE' AND et.created_at_ms>=?",
            (start_ms,),
        ).fetchall()
        metrics["queue_latency_ms"] = [int(row[0]) for row in rows if row[0] is not None]
        metrics["end_to_end_latency_ms"] = [int(row[1]) for row in rows if row[1] is not None]
        row = connection.execute(
            "SELECT COUNT(*) FROM embedding_tasks WHERE state='FAILED'"
        ).fetchone()
        metrics["failed_tasks"] = int(row[0]) if row else 0
        metrics["available"] = True
    except sqlite3.Error as exc:
        metrics["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if connection is not None:
            connection.close()
    return metrics


# ---------------------------------------------------------------------------
# daemon mode
# ---------------------------------------------------------------------------
def _collect_daemon(config: AppConfig, *, duration_seconds: float,
                    interval_seconds: float, output_path: Path,
                    daemon: dict[str, Any]) -> dict[str, Any]:
    from recall.service.ipc import IPCClient, IPCError, IPCUnavailable

    pid = int(daemon["pid"])
    client = IPCClient(socket_path(), timeout=10.0)
    status: dict[str, Any] | None = None
    storage: dict[str, Any] | None = None
    ipc_error: str | None = None
    try:
        status = client.call_sync("status")
        storage = client.call_sync("storage_stats")
    except (IPCError, IPCUnavailable, OSError) as exc:
        ipc_error = f"{type(exc).__name__}: {exc}"

    started_utc = utc_iso()
    started_perf = time.perf_counter()
    start_ms = int(time.time() * 1000)
    previous = _process_snapshot(pid)
    previous_time = started_perf
    samples: list[dict[str, Any]] = []
    baseline_storage = int(storage.get("total_bytes", 0)) if storage else None

    deadline = started_perf + duration_seconds
    while True:
        now = time.perf_counter()
        remaining = deadline - now
        if remaining <= 0:
            break
        time.sleep(min(interval_seconds, remaining))
        sampled_at = time.perf_counter()
        elapsed = sampled_at - started_perf
        current = _process_snapshot(pid)
        cpu = _cpu_percent(previous.get("cpu_ticks"), current.get("cpu_ticks"),
                           sampled_at - previous_time)
        previous = current
        previous_time = sampled_at
        try:
            storage = client.call_sync("storage_stats")
        except (IPCError, IPCUnavailable, OSError) as exc:
            ipc_error = ipc_error or f"{type(exc).__name__}: {exc}"
        try:
            status = client.call_sync("status")
        except (IPCError, IPCUnavailable, OSError) as exc:
            ipc_error = ipc_error or f"{type(exc).__name__}: {exc}"
        tasks = (status or {}).get("tasks", {})
        samples.append({
            "elapsed_seconds": round(elapsed, 3),
            "cpu_percent": cpu,
            "cpu_percent_normalized": (
                round(cpu / (os.cpu_count() or 1), 3) if cpu is not None else None
            ),
            "rss_mb": round(current["rss_bytes"] / (1024 * 1024), 3)
            if current.get("rss_bytes") else None,
            "threads": current.get("threads"),
            "embedding_queue_depth": int(tasks.get("PENDING", 0)) + int(tasks.get("RUNNING", 0)),
            "failed_tasks": int(tasks.get("FAILED", 0)),
            "capture_queue_depth": (status or {}).get("queue_size"),
            "storage_total_bytes": int(storage.get("total_bytes", 0)) if storage else None,
            "snapshots": int(storage.get("snapshots", 0)) if storage else None,
            "indexed": int(storage.get("indexed", 0)) if storage else None,
        })

    db_metrics = _read_db_metrics(config.data_path() / "metadata.db", start_ms)
    final_storage = int(storage.get("total_bytes", 0)) if storage else None
    cpu_values = [row["cpu_percent"] for row in samples if row["cpu_percent"] is not None]
    rss_values = [row["rss_mb"] for row in samples if row["rss_mb"] is not None]
    queue_values = [row["embedding_queue_depth"] for row in samples]
    elapsed = time.perf_counter() - started_perf
    growth = (
        final_storage - baseline_storage
        if final_storage is not None and baseline_storage is not None else None
    )
    payload: dict[str, Any] = {
        "benchmark": "system_resources",
        "schema_version": 1,
        "status": ("OK" if ipc_error is None else "PARTIAL") if samples else "ERROR",
        "mode": "daemon",
        "reason": ipc_error,
        "started_at_utc": started_utc,
        "finished_at_utc": utc_iso(),
        "output_path": str(output_path),
        "params": {
            "duration_seconds": duration_seconds,
            "interval_seconds": interval_seconds,
            "daemon": daemon,
        },
        "environment": environment_info(),
        "gpu": {"start": collect_gpu_metrics(), "end": collect_gpu_metrics()},
        "embedding": {
            "source": "daemon IPC status",
            "queue_depth_max": max(queue_values) if queue_values else None,
            "queue_depth_last": queue_values[-1] if queue_values else None,
        },
        "samples": samples,
        "summary": {
            "sample_count": len(samples),
            "cpu_percent": {
                "mean": round(statistics.fmean(cpu_values), 3) if cpu_values else None,
                "max": round(max(cpu_values), 3) if cpu_values else None,
            },
            "rss_mb": {
                "mean": round(statistics.fmean(rss_values), 3) if rss_values else None,
                "max": round(max(rss_values), 3) if rss_values else None,
            },
            "ocr_latency": latency_summary(db_metrics["ocr_latency_ms"]),
            "capture_latency": {
                "latency": latency_summary([]),
                "note": "the daemon IPC does not expose per-capture latency; field is null",
            },
            "embedding_queue_depth": {
                "mean": round(statistics.fmean(queue_values), 3) if queue_values else None,
                "max": max(queue_values) if queue_values else None,
            },
            "failed_tasks": (status or {}).get("tasks", {}).get("FAILED", 0),
            "failed_tasks_db": db_metrics["failed_tasks"],
            "storage_growth_bytes": growth,
            "storage_growth_bytes_per_second": (
                round(growth / elapsed, 3) if growth is not None and elapsed > 0 else None
            ),
            "storage_baseline_bytes": baseline_storage,
            "storage_final_bytes": final_storage,
            "queue_latency": latency_summary(db_metrics["queue_latency_ms"]),
            "end_to_end_indexing_latency": latency_summary(
                db_metrics["end_to_end_latency_ms"]
            ),
        },
        "db_metrics": db_metrics,
        "limitations": [
            "Daemon mode reads SQLite while the daemon writes; WAL readers see committed rows.",
            "Capture latency is not exposed by the daemon IPC and is reported as null.",
            "CPU percent is process-wide relative to one core; >100% means multiple threads.",
        ],
    }
    write_json(output_path, payload)
    return payload


# ---------------------------------------------------------------------------
# in-process mode
# ---------------------------------------------------------------------------
class _TimedMockBackend(MockCaptureBackend):
    """Mock capture backend that records the real mock-render latency.

    The stock mock embeds a 13-digit epoch-ms value in the frame. Some of those
    values satisfy the Luhn check used by the privacy filter, which would
    occasionally discard benchmark snapshots as "credit cards". The benchmark
    therefore renders its own deterministic frames with only a short frame
    counter, and uses the redact policy as an extra guard.
    """

    name = "mock"

    def __init__(self) -> None:
        super().__init__(
            width=1280,
            height=720,
            titles=["jenkins GPU failure", "embedding pipeline", "vector search"],
            app="MockTerminal",
            static=False,
        )
        self.capture_latencies_ms: list[float] = []

    def _render(self, index: int) -> Image.Image:
        palette = [(24, 24, 28), (210, 225, 240), (26, 60, 34), (64, 24, 70)]
        background = palette[index % len(palette)]
        foreground = (20, 20, 20) if sum(background) > 360 else (235, 235, 235)
        image = Image.new("RGB", (self.width, self.height), background)
        draw = ImageDraw.Draw(image)
        title = self.titles[index % len(self.titles)]
        draw.rectangle([40, 40, self.width - 40, 90], fill=foreground)
        draw.text((60, 55), f"MockTerminal — {title}",
                  fill=background if sum(foreground) > 300 else (240, 240, 240))
        offset = (index * 97) % max(1, self.width - 200)
        draw.rectangle([offset, self.height - 160, offset + 180,
                        self.height - 40], fill=foreground)
        lines = [
            "$ systemctl status jenkins",
            "jenkins.service - Jenkins Continuous Integration Server",
            "Active: failed (Result: exit-code)",
            "jenkins[4211]: ERROR: GPU initialization error code 0x1F",
            "jenkins[4211]: HIP error: no ROCm-capable device found",
            f"frame={index}",
        ]
        for line_index, line in enumerate(lines):
            draw.text((60, 140 + line_index * 34), line, fill=foreground)
        return image

    def capture(self):
        started = time.perf_counter()
        frames = super().capture()
        self.capture_latencies_ms.append(round((time.perf_counter() - started) * 1000.0, 4))
        return frames


async def _collect_inprocess(config: AppConfig, *, duration_seconds: float,
                            interval_seconds: float, output_path: Path) -> dict[str, Any]:
    from recall.embedding.client import EmbeddingClient
    from recall.service.facade import Recall

    workdir = make_workdir("system-")
    backend = _TimedMockBackend()
    capture_interval = max(0.5, min(2.0, interval_seconds))
    cfg = config.model_copy(update={
        "capture": config.capture.model_copy(update={
            "enabled": True,
            "backend": "mock",
            "interval_seconds": capture_interval,
            "max_queue_size": 8,
            "image_scale": 1.0,
        }),
        "ocr": config.ocr.model_copy(update={"enabled": True, "workers": 1}),
        "privacy": config.privacy.model_copy(update={
            "require_consent": False,
            "sensitive_content_policy": "redact",
        }),
    })

    client = EmbeddingClient(cfg.embedding)
    embedding: dict[str, Any] = {
        "available": False,
        "health_check": None,
        "dimension": None,
        "error": None,
        "base_url": cfg.embedding.base_url,
        "model": cfg.embedding.model,
    }
    try:
        embedding["health_check"] = await asyncio.wait_for(
            client.health_check(), timeout=10.0
        )
    except Exception as exc:  # noqa: BLE001 - availability probe only
        embedding["health_check"] = False
        embedding["error"] = f"{type(exc).__name__}: {exc}"
    try:
        await asyncio.wait_for(client.probe_dimension(), timeout=10.0)
        embedding["available"] = True
        embedding["dimension"] = client.dimension
        embedding["error"] = None
    except Exception as exc:  # noqa: BLE001 - pipeline still runs locally
        embedding["available"] = False
        embedding["error"] = f"{type(exc).__name__}: {exc}"

    facade = None
    workers: list[asyncio.Task] = []
    stop_event = asyncio.Event()
    samples: list[dict[str, Any]] = []
    warmup: dict[str, Any] = {}
    started_utc = utc_iso()
    started_perf = time.perf_counter()
    start_ms = int(time.time() * 1000)
    gpu_start = collect_gpu_metrics()
    try:
        facade = Recall(cfg, data_path=workdir, backend=backend, client=client)
        ocr_samples: list[dict[str, Any]] = []
        if facade.ocr_worker is not None:
            original_recognize = facade.ocr_worker.recognize_with_retry

            async def _timed_ocr(image):
                started = time.perf_counter()
                result = await original_recognize(image)
                ocr_samples.append({
                    "duration_ms": round(float(result.duration_ms), 4),
                    "wall_ms": round((time.perf_counter() - started) * 1000.0, 4),
                    "chars": len(result.text or ""),
                })
                return result

            facade.ocr_worker.recognize_with_retry = _timed_ocr
        backend.initialize()
        warm_frame = backend.capture()[0]
        warm_started = time.perf_counter()
        warm_snapshot = await facade.capture.process_frame(warm_frame)
        warmup = {
            "ocr_warmup_ms": round((time.perf_counter() - warm_started) * 1000.0, 3),
            "snapshot_id": warm_snapshot.id if warm_snapshot else None,
            "capture_ms": backend.capture_latencies_ms[-1]
            if backend.capture_latencies_ms else None,
            "note": "deleted before measurement; excluded from all metrics",
        }
        if ocr_samples:
            warmup["ocr_duration_ms"] = ocr_samples[-1]["duration_ms"]
            warmup["ocr_wall_ms"] = ocr_samples[-1]["wall_ms"]
        if warm_snapshot is not None:
            try:
                warmup["deleted"] = facade.delete_snapshot(warm_snapshot.id)
            except Exception as exc:  # noqa: BLE001 - warmup cleanup only
                warmup["deleted"] = False
                warmup["delete_error"] = f"{type(exc).__name__}: {exc}"
        ocr_samples.clear()
        backend.capture_latencies_ms.clear()

        baseline_storage = facade.storage_stats()
        baseline_dir_bytes = _directory_size(workdir)
        previous = _process_snapshot(os.getpid())
        started_perf = time.perf_counter()
        start_ms = int(time.time() * 1000)
        workers = await facade.start_workers(stop_event)
        deadline = started_perf + duration_seconds
        previous_sample_time = started_perf
        while True:
            now = time.perf_counter()
            remaining = deadline - now
            if remaining <= 0:
                break
            await asyncio.sleep(min(interval_seconds, remaining))
            elapsed = time.perf_counter() - started_perf
            current = _process_snapshot(os.getpid())
            cpu = _cpu_percent(previous.get("cpu_ticks"), current.get("cpu_ticks"),
                               elapsed - (previous_sample_time - started_perf))
            previous = current
            previous_sample_time = time.perf_counter()
            counts = facade.tasks.counts()
            status = facade.capture.status()
            storage = facade.storage_stats()
            samples.append({
                "elapsed_seconds": round(elapsed, 3),
                "cpu_percent": cpu,
                "cpu_percent_normalized": (
                    round(cpu / (os.cpu_count() or 1), 3) if cpu is not None else None
                ),
                "rss_mb": round(current["rss_bytes"] / (1024 * 1024), 3)
                if current.get("rss_bytes") else None,
                "threads": current.get("threads"),
                "embedding_queue_depth": int(counts.get("PENDING", 0))
                + int(counts.get("RUNNING", 0)),
                "failed_tasks": int(counts.get("FAILED", 0)),
                "embedding_worker_failures": facade.embedding_worker.failed,
                "capture_queue_depth": status.get("queue_size"),
                "storage_total_bytes": storage.get("total_bytes"),
                "storage_dir_bytes": _directory_size(workdir),
                "snapshots": storage.get("snapshots"),
                "indexed": storage.get("indexed"),
            })

        # Stop the real workers, then read final counters and DB metrics.
        facade.capture.stop()
        facade.embedding_worker.stop()
        stop_event.set()
        for task in workers:
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True),
                                   timeout=30.0)
        except asyncio.TimeoutError:
            pass

        elapsed = time.perf_counter() - started_perf
        final_status = facade.capture.status()
        final_storage = facade.storage_stats()
        final_dir_bytes = _directory_size(workdir)
        counts = facade.tasks.counts()
        worker_failed = facade.embedding_worker.failed
        worker_last_error = facade.embedding_worker.last_error
        db_metrics = _read_db_metrics(workdir / "metadata.db", start_ms)
        gpu_end = collect_gpu_metrics()

        cpu_values = [row["cpu_percent"] for row in samples if row["cpu_percent"] is not None]
        cpu_normalized = [row["cpu_percent_normalized"] for row in samples
                          if row["cpu_percent_normalized"] is not None]
        rss_values = [row["rss_mb"] for row in samples if row["rss_mb"] is not None]
        queue_values = [row["embedding_queue_depth"] for row in samples]
        capture_values = backend.capture_latencies_ms
        growth = (final_storage.get("total_bytes", 0)
                  - baseline_storage.get("total_bytes", 0))
        dir_growth = final_dir_bytes - baseline_dir_bytes
        measurement_snapshots = int(final_storage.get("snapshots", 0))
        payload: dict[str, Any] = {
            "benchmark": "system_resources",
            "schema_version": 1,
            "status": "OK" if samples and measurement_snapshots >= 1 else "PARTIAL",
            "mode": "inprocess_mock_capture",
            "reason": None,
            "started_at_utc": started_utc,
            "finished_at_utc": utc_iso(),
            "output_path": str(output_path),
            "params": {
                "duration_seconds": duration_seconds,
                "interval_seconds": interval_seconds,
                "capture_interval_seconds": capture_interval,
                "capture_backend": "mock (synthetic frames, real local OCR)",
                "ocr_workers": 1,
                "data_dir": "temporary (removed)",
            },
            "environment": environment_info(),
            "gpu": {"start": gpu_start, "end": gpu_end},
            "embedding": embedding,
            "warmup": warmup,
            "samples": samples,
            "ocr_samples": ocr_samples,
            "summary": {
                "sample_count": len(samples),
                "duration_seconds": round(elapsed, 3),
                "cpu_percent": {
                    "mean": round(statistics.fmean(cpu_values), 3) if cpu_values else None,
                    "max": round(max(cpu_values), 3) if cpu_values else None,
                    "note": "process-wide CPU including OCR and embedding threads; "
                            "relative to one core.",
                },
                "cpu_percent_normalized": {
                    "mean": round(statistics.fmean(cpu_normalized), 3)
                    if cpu_normalized else None,
                    "max": round(max(cpu_normalized), 3) if cpu_normalized else None,
                    "note": "same values divided by os.cpu_count().",
                },
                "rss_mb": {
                    "mean": round(statistics.fmean(rss_values), 3) if rss_values else None,
                    "max": round(max(rss_values), 3) if rss_values else None,
                },
                "ocr_latency": latency_summary(
                    [sample["duration_ms"] for sample in ocr_samples]
                ),
                "ocr_latency_source": "instrumented OCRWorker.recognize_with_retry",

                "capture_latency": latency_summary(capture_values),
                "embedding_queue_depth": {
                    "mean": round(statistics.fmean(queue_values), 3) if queue_values else None,
                    "max": max(queue_values) if queue_values else None,
                },
                "failed_tasks": counts.get("FAILED", 0),
                "embedding_worker_failures": worker_failed,
                "embedding_worker_last_error": worker_last_error,
                "storage_growth_bytes": growth,
                "storage_growth_bytes_per_second": (
                    round(growth / elapsed, 3) if elapsed > 0 else None
                ),
                "storage_baseline_bytes": baseline_storage.get("total_bytes"),
                "storage_final_bytes": final_storage.get("total_bytes"),
                "storage_dir_growth_bytes": dir_growth,
                "measurement_snapshots": measurement_snapshots,
                "queue_latency": latency_summary(db_metrics["queue_latency_ms"]),
                "end_to_end_indexing_latency": latency_summary(
                    db_metrics["end_to_end_latency_ms"]
                ),
            },
            "pipeline": {
                "capture": final_status,
                "tasks": counts,
                "storage": final_storage,
            },
            "db_metrics": db_metrics,
            "limitations": [
                "Capture is the deterministic mock backend, so capture latency measures "
                "synthetic frame rendering, not X11/Wayland screen grabbing.",
                "OCR is the real local RapidOCR engine in the real CaptureService.",
                "With no embedding server, end-to-end indexing latency has no samples and "
                "the queue grows; that absence is explicit, not filled in.",
                "The in-process measurement includes the benchmark process overhead itself.",
            ],
        }
        write_json(output_path, payload)
        return payload
    except Exception as exc:  # noqa: BLE001 - benchmark boundary
        payload = {
            "benchmark": "system_resources",
            "schema_version": 1,
            "status": "ERROR",
            "mode": "inprocess_mock_capture",
            "reason": f"{type(exc).__name__}: {exc}",
            "started_at_utc": started_utc,
            "finished_at_utc": utc_iso(),
            "output_path": str(output_path),
            "traceback": traceback.format_exc(limit=8),
            "samples": samples,
            "embedding": embedding,
        }
        write_json(output_path, payload)
        return payload
    finally:
        if facade is not None:
            facade.capture.stop()
            facade.embedding_worker.stop()
        stop_event.set()
        for task in workers:
            task.cancel()
        if workers:
            try:
                await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True),
                                       timeout=30.0)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                pass
        if facade is not None:
            try:
                await facade.aclose()
            except Exception:  # noqa: BLE001
                facade.close()
        try:
            backend.close()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------
def collect(config: AppConfig, *, duration_seconds: float = 10,
            interval_seconds: float = 2, output=None) -> dict[str, Any]:
    """Measure daemon or in-process pipeline resources and write a JSON result."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    output_path = resolve_output("system_resources", output)
    daemon = _detect_daemon()
    if daemon["running"]:
        payload = _collect_daemon(config, duration_seconds=duration_seconds,
                                  interval_seconds=interval_seconds, output_path=output_path,
                                  daemon=daemon)
    else:
        payload = asyncio.run(_collect_inprocess(
            config, duration_seconds=duration_seconds, interval_seconds=interval_seconds,
            output_path=output_path,
        ))
        payload["params"]["daemon_detection"] = daemon
    _print_report(payload)
    print(f"\nJSON written to {output_path}")
    return payload


def _print_report(payload: dict[str, Any]) -> None:
    print(f"\nsystem_resources: mode={payload['mode']} status={payload['status']} "
          f"duration={payload['params']['duration_seconds']}s")
    if payload.get("reason"):
        print(f"  reason: {payload['reason']}")
    embedding = payload.get("embedding", {})
    if payload["mode"] == "inprocess_mock_capture":
        print(f"  embedding server: {'available' if embedding.get('available') else 'unavailable'} "
              f"({embedding.get('base_url')})")
    summary = payload.get("summary", {})
    if not summary:
        return
    print(f"  {'metric':<30} {'value':>28}")
    print("  " + "-" * 60)
    cpu = summary.get("cpu_percent", {})
    rss = summary.get("rss_mb", {})
    ocr = summary.get("ocr_latency", {})
    capture = summary.get("capture_latency", {})
    e2e = summary.get("end_to_end_indexing_latency", {})
    queue = summary.get("embedding_queue_depth", {})
    cpu_text = f"{_n(cpu.get('mean'))} / {_n(cpu.get('max'))}"
    rss_text = f"{_n(rss.get('mean'))} / {_n(rss.get('max'))}"
    ocr_text = f"{_n(ocr.get('p50_ms'))} / {_n(ocr.get('p95_ms'))}"
    capture_text = f"{_n(capture.get('p50_ms'))} / {_n(capture.get('p95_ms'))}"
    queue_text = f"{_n(queue.get('mean'))} / {_n(queue.get('max'))}"
    failed_text = f"{summary.get('failed_tasks')} / {summary.get('embedding_worker_failures', 0)}"
    e2e_text = f"{_n(e2e.get('p50_ms'))} / {_n(e2e.get('p95_ms'))}"
    print(f"  {'CPU % (mean/max)':<30} {cpu_text:>28}")
    print(f"  {'RSS MB (mean/max)':<30} {rss_text:>28}")
    print(f"  {'OCR p50/p95 ms':<30} {ocr_text:>28}")
    print(f"  {'capture p50/p95 ms':<30} {capture_text:>28}")
    print(f"  {'queue depth mean/max':<30} {queue_text:>28}")
    print(f"  {'failed tasks (state/worker)':<30} {failed_text:>28}")
    print(f"  {'storage growth bytes':<30} {str(summary.get('storage_growth_bytes')):>28}")
    print(f"  {'e2e indexing p50/p95 ms':<30} {e2e_text:>28}")
    print(f"  {'e2e samples':<30} {str(e2e.get('count')):>28}")


def _n(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure Recall daemon or in-process pipeline resource usage"
    )
    parser.add_argument("--duration", type=float, default=10,
                        help="measurement duration in seconds (default: 10)")
    parser.add_argument("--interval", type=float, default=2,
                        help="sampling interval in seconds (default: 2)")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: benchmarks/results/system_resources_<utc>.json)")
    parser.add_argument("--config", default=None, help="optional Recall YAML config")
    args = parser.parse_args(argv)
    if args.duration <= 0 or args.interval <= 0:
        parser.error("--duration and --interval must be positive")
    config = load_config(args.config)
    payload = collect(config, duration_seconds=args.duration,
                      interval_seconds=args.interval, output=args.output)
    return 0 if payload["status"] in ("OK", "PARTIAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
