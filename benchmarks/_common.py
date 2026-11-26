"""Shared helpers for the Recall benchmark suite.

Nothing in here is allowed to fabricate a measurement: helpers only format real
samples, resolve output paths and collect best-effort hardware data.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARK_DIR / "results"
TMP_DIR = RESULTS_DIR / "tmp"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(moment: datetime | None = None) -> str:
    return (moment or utc_now()).isoformat(timespec="milliseconds")


def utc_stamp(moment: datetime | None = None) -> str:
    return (moment or utc_now()).strftime("%Y%m%dT%H%M%SZ")


def resolve_output(name: str, output: str | os.PathLike[str] | None) -> Path:
    """Return the JSON destination, creating its parent directory."""
    if output:
        path = Path(output).expanduser()
    else:
        path = RESULTS_DIR / f"{name}_{utc_stamp()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path | str, payload: dict) -> Path:
    """Write JSON atomically so a crash cannot leave a half-written result."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


def make_workdir(prefix: str) -> Path:
    """Create a uniquely named temporary directory under benchmarks/results/tmp."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(TMP_DIR)))


def _clean_number(value: float) -> float:
    return round(float(value), 4)


def latency_summary(samples: Iterable[float]) -> dict[str, Any]:
    """Percentile summary for real latency samples (milliseconds)."""
    values = [float(v) for v in samples if v is not None and math.isfinite(v)]
    if not values:
        return {
            "count": 0,
            "min_ms": None,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    values.sort()
    count = len(values)
    return {
        "count": count,
        "min_ms": _clean_number(values[0]),
        "mean_ms": _clean_number(sum(values) / count),
        "p50_ms": _clean_number(_percentile(values, 50)),
        "p95_ms": _clean_number(_percentile(values, 95)),
        "p99_ms": _clean_number(_percentile(values, 99)),
        "max_ms": _clean_number(values[-1]),
        "method": "linear interpolation over sorted raw samples",
    }


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Inclusive linear-interpolation percentile (equivalent to numpy default)."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * (pct / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def summarize_rate(values: Sequence[float], total_seconds: float) -> dict[str, Any]:
    return {
        "count": len(values),
        "wall_seconds": _clean_number(total_seconds),
        "per_second": _clean_number(len(values) / total_seconds) if total_seconds > 0 else None,
    }


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nested_measurement(container: Any) -> dict[str, Any] | None:
    if not isinstance(container, dict):
        return None
    value = _finite_number(container.get("value"))
    if value is None:
        return None
    return {"value": value, "unit": container.get("unit")}


def collect_gpu_metrics() -> dict[str, Any]:
    """Best-effort AMD GPU metrics via ``amd-smi metric --json``.

    Many consumer APUs expose VRAM but report ``N/A`` for busy percentage or
    socket power. Those fields stay ``null``; nothing is inferred.
    """
    result: dict[str, Any] = {
        "available": False,
        "source": "amd-smi metric --json",
        "captured_at_utc": utc_iso(),
        "gpu_index": None,
        "utilization_percent": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "power_w": None,
        "temperature_c": None,
        "error": None,
    }
    try:
        completed = subprocess.run(
            ["amd-smi", "metric", "--json"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    if completed.returncode != 0:
        result["error"] = (
            f"amd-smi exited {completed.returncode}: "
            f"{(completed.stderr or completed.stdout).strip()[:300]}"
        )
        return result
    try:
        payload = json.loads(completed.stdout)
        gpu = payload["gpu_data"][0]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        result["error"] = f"cannot parse amd-smi output: {type(exc).__name__}: {exc}"
        return result

    result["available"] = True
    result["gpu_index"] = gpu.get("gpu")
    result["utilization_percent"] = _finite_number(gpu.get("usage"))

    memory = gpu.get("mem_usage") or {}
    used = _nested_measurement(memory.get("used_vram"))
    total = _nested_measurement(memory.get("total_vram"))
    if used and used["unit"] in ("MB", "MiB"):
        result["vram_used_mb"] = used["value"]
    if total and total["unit"] in ("MB", "MiB"):
        result["vram_total_mb"] = total["value"]

    power = gpu.get("power") or {}
    result["power_w"] = _finite_number(power.get("socket_power"))

    temperature = gpu.get("temperature") or {}
    edge = _nested_measurement(temperature.get("edge"))
    if edge and edge["unit"] == "C":
        result["temperature_c"] = edge["value"]
    return result


def environment_info() -> dict[str, Any]:
    import numpy
    import PIL
    import pyarrow

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "hostname": platform.node(),
        "cwd": os.getcwd(),
        "numpy": numpy.__version__,
        "pyarrow": pyarrow.__version__,
        "pillow": PIL.__version__,
    }
    try:
        import lancedb

        info["lancedb"] = lancedb.__version__
    except Exception:  # pragma: no cover - import guard
        info["lancedb"] = None
    return info
