"""Embedding-server latency/throughput benchmark.

This benchmark talks to the **configured real server only**. There is no mock
transport and no synthetic fallback: if the server is unreachable, the JSON
result says ``"status": "NOT_RUN"`` and no latency/throughput numbers are
written.

Measured workloads
------------------
* text embeddings at the requested concurrency
* image-only embeddings at 1280x720, 1920x1080 and 2560x1440
* image + OCR-text embeddings at OCR lengths 0 / 200 / 2000 characters
* cold start (the first ``/v1/embeddings`` call after client construction)
  versus warm requests
* a text concurrency sweep at 1, 2, 4 and 8

Synthetic screenshots are rendered in memory with Pillow (colored rectangles,
panels and text); nothing user-specific is sent. GPU fields come from
``amd-smi`` when available and stay ``null`` otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time
import traceback
from dataclasses import asdict
from typing import Any, Awaitable, Callable, Sequence

from PIL import Image, ImageDraw, ImageFont

from benchmarks._common import (
    collect_gpu_metrics,
    environment_info,
    latency_summary,
    resolve_output,
    utc_iso,
    write_json,
)
from recall.config import AppConfig, load_config
from recall.embedding.client import EmbeddingClient, EmbeddingError
from recall.embedding.preprocessing import prepare_image
from recall.embedding.protocol import snapshot_payload, text_payload

RESOLUTIONS = ((1280, 720), (1920, 1080), (2560, 1440))
OCR_LENGTHS = (0, 200, 2000)
CONCURRENCY_LEVELS = (1, 2, 4, 8)
TEXT_QUERIES = (
    "jenkins build failed with GPU initialization error",
    "HIP error no ROCm capable device found",
    "scaled dot product attention implementation in python",
    "github actions pipeline failed unit tests",
    "embeddings API request and response documentation",
    "transformer encoder decoder architecture paper",
    "截图 OCR 向量检索 桌面记忆",
    "find the screenshot where the CI build failed",
    "AMD GPU utilization and VRAM dashboard",
    "vector database storing multimodal screenshot embeddings",
)
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def _font(size: int, *, mono: bool = False) -> ImageFont.ImageFont:
    path = FONT_MONO if mono else FONT_REGULAR
    try:
        return ImageFont.truetype(path, size)
    except OSError:  # pragma: no cover - font is present on the target machine
        return ImageFont.load_default()


def _make_image(width: int, height: int) -> Image.Image:
    """Render a deterministic, synthetic desktop-like screenshot."""
    scale = width / 1280.0
    image = Image.new("RGB", (width, height), (22, 24, 30))
    draw = ImageDraw.Draw(image)
    title_font = _font(max(12, int(22 * scale)))
    mono_font = _font(max(10, int(18 * scale)), mono=True)
    small_font = _font(max(9, int(14 * scale)))

    draw.rectangle([0, 0, width, int(46 * scale)], fill=(52, 56, 68))
    draw.ellipse([int(16 * scale), int(14 * scale), int(34 * scale), int(32 * scale)],
                 fill=(235, 92, 92))
    draw.ellipse([int(42 * scale), int(14 * scale), int(60 * scale), int(32 * scale)],
                 fill=(235, 190, 80))
    draw.ellipse([int(68 * scale), int(14 * scale), int(86 * scale), int(32 * scale)],
                 fill=(110, 205, 120))
    draw.text((int(110 * scale), int(12 * scale)),
              "recall-benchmark — synthetic screen", font=title_font, fill=(235, 238, 245))

    panel = [int(30 * scale), int(70 * scale), int(width * 0.52), int(height * 0.72)]
    draw.rectangle(panel, fill=(33, 37, 46), outline=(80, 88, 105), width=max(1, int(scale)))
    lines = (
        "$ systemctl status jenkins",
        "jenkins.service - Jenkins Continuous Integration Server",
        "Active: failed (Result: exit-code)",
        "jenkins[4211]: ERROR: GPU initialization error code 0x1F",
        "jenkins[4211]: HIP error: no ROCm-capable device found",
        "Build step 'Run GPU tests' marked build as failure",
        "vector_search: 10000 rows, cosine distance, top_k=10",
        "embedding: 768 dims, normalized, latency p95=41 ms",
    )
    for index, line in enumerate(lines):
        draw.text((int(52 * scale), int(96 * scale + index * 32 * scale)),
                  line, font=mono_font, fill=(198, 208, 220))

    chart_box = [int(width * 0.56), int(height * 0.12), int(width * 0.95),
                 int(height * 0.46)]
    draw.rectangle(chart_box, fill=(28, 32, 40), outline=(80, 88, 105), width=max(1, int(scale)))
    for index in range(9):
        bar_height = int((0.12 + 0.035 * index) * height * 0.28)
        x0 = int(width * 0.58 + index * width * 0.04)
        draw.rectangle([x0, int(height * 0.44) - bar_height,
                        x0 + int(width * 0.022), int(height * 0.44)],
                       fill=(86, 156, 214))
    draw.text((int(width * 0.585), int(height * 0.135)), "GPU utilization 87%",
              font=small_font, fill=(220, 228, 238))

    info_box = [int(width * 0.56), int(height * 0.52), int(width * 0.95),
                int(height * 0.88)]
    draw.rectangle(info_box, fill=(28, 32, 40), outline=(80, 88, 105), width=max(1, int(scale)))
    info_lines = (
        "VRAM used 42.3 / 64.0 GB",
        "Socket power 118 W",
        "Temperature 71 C",
        "Screenshots indexed 1,284",
        "OCR queue 0   Embedding queue 2",
    )
    for index, line in enumerate(info_lines):
        draw.text((int(width * 0.585), int(height * 0.55 + index * 42 * scale)),
                  line, font=title_font, fill=(222, 230, 240))
    draw.text((int(width * 0.585), int(height * 0.93)),
              "synthetic benchmark content — no user data",
              font=small_font, fill=(150, 158, 172))
    return image


def _make_ocr_text(length: int) -> str:
    if length <= 0:
        return ""
    unit = ("GPU initialization error code 0x1F observed in jenkins build; "
            "HIP error: no ROCm-capable device found; recall synthetic OCR text. ")
    return (unit * (length // len(unit) + 1))[:length]


def _text_request_bytes(model: str, text: str) -> int:
    payload = text_payload(model, text)
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _image_request_bytes(model: str, jpeg_bytes: bytes, ocr_text: str) -> int:
    payload = snapshot_payload(model, jpeg_bytes, ocr_text)
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _payload_stats(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values = [sample["request_bytes"] for sample in samples if sample.get("ok")]
    if not values:
        return {"count": 0, "min": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "mean": round(sum(values) / len(values), 1),
        "max": max(values),
    }


def _summarize(name: str, samples: list[dict[str, Any]], wall_seconds: float,
               concurrency: int, *, is_image: bool,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ok = [sample for sample in samples if sample.get("ok")]
    failed = [sample for sample in samples if not sample.get("ok")]
    error_types: dict[str, int] = {}
    for sample in failed:
        key = str(sample.get("error_type") or "unknown")
        error_types[key] = error_types.get(key, 0) + 1
    summary = {
        "workload": name,
        "requested_concurrency": concurrency,
        "samples": len(samples),
        "ok": len(ok),
        "errors": len(failed),
        "error_rate": round(len(failed) / len(samples), 4) if samples else None,
        "wall_seconds": round(wall_seconds, 6),
        "latency": latency_summary([sample["latency_ms"] for sample in ok]),
        "requests_per_second": round(len(samples) / wall_seconds, 3) if wall_seconds else None,
        "successful_requests_per_second": (
            round(len(ok) / wall_seconds, 3) if wall_seconds else None
        ),
        "images_per_second": (
            round(len(ok) / wall_seconds, 3) if is_image and wall_seconds else None
        ),
        "payload_bytes": _payload_stats(samples),
        "error_types": error_types,
    }
    if extra:
        summary.update(extra)
    return summary


async def _timed_call(
    call: Callable[[], Awaitable[list[float]]], metadata: dict[str, Any]
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        vector = await call()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "ok": True,
            "latency_ms": round(elapsed_ms, 4),
            "dimension": len(vector),
            "error_type": None,
            "error": None,
            **metadata,
        }
    except Exception as exc:  # noqa: BLE001 - records the real failure, never retries silently
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "ok": False,
            "latency_ms": round(elapsed_ms, 4),
            "dimension": None,
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {exc}"[:600],
            **metadata,
        }


async def _run_workload(
    *,
    name: str,
    count: int,
    concurrency: int,
    make_call: Callable[[int], Awaitable[list[float]]],
    make_metadata: Callable[[int], dict[str, Any]],
    is_image: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def worker(index: int) -> dict[str, Any]:
        async with semaphore:
            return await _timed_call(lambda: make_call(index), make_metadata(index))

    started = time.perf_counter()
    samples = await asyncio.gather(*(worker(index) for index in range(count)))
    wall_seconds = time.perf_counter() - started
    summary = _summarize(name, list(samples), wall_seconds, concurrency,
                         is_image=is_image)
    return summary, list(samples), wall_seconds


async def _gpu_sampler(samples: list[dict[str, Any]], stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            samples.append(await asyncio.to_thread(collect_gpu_metrics))
        except Exception as exc:  # noqa: BLE001 - best effort only
            samples.append({"available": False, "source": "amd-smi metric --json",
                            "captured_at_utc": utc_iso(),
                            "error": f"{type(exc).__name__}: {exc}"})
        try:
            await asyncio.wait_for(stop.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            pass


def _gpu_document(samples: list[dict[str, Any]]) -> dict[str, Any]:
    available = [sample for sample in samples if sample.get("available")]
    return {
        "available": bool(available),
        "source": "amd-smi metric --json (best effort)",
        "sample_count": len(samples),
        "samples": samples,
        "note": (
            "Fields are null when amd-smi reports N/A; this APU often exposes "
            "VRAM but not utilization/power."
        ),
    }


def _print_table(summaries: Sequence[dict[str, Any]]) -> None:
    print()
    header = (
        f"{'workload':<34}  {'conc':>4}  {'n':>4}  {'ok':>4}  {'err%':>5}  "
        f"{'p50':>8}  {'p95':>8}  {'p99':>8}  {'req/s':>9}  {'img/s':>8}  "
        f"{'payload B':>10}"
    )
    print(header)
    print("-" * len(header))
    for summary in summaries:
        latency = summary["latency"]
        payload = summary["payload_bytes"]
        err = summary["error_rate"]
        print(
            f"{summary['workload']:<34}  {summary['requested_concurrency']:>4}  "
            f"{summary['samples']:>4}  {summary['ok']:>4}  "
            f"{(f'{err * 100:.1f}' if err is not None else 'n/a'):>5}  "
            f"{_num(latency['p50_ms']):>8}  {_num(latency['p95_ms']):>8}  "
            f"{_num(latency['p99_ms']):>8}  "
            f"{_num(summary['requests_per_second']):>9}  "
            f"{_num(summary['images_per_second']):>8}  "
            f"{_num(payload['mean']):>10}"
        )
    print("\nLatencies are milliseconds; payload is the mean JSON request body size.")


def _num(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _not_run_payload(config: AppConfig, *, reason: str, health: dict[str, Any],
                     output_path) -> dict[str, Any]:
    return {
        "benchmark": "embedding_latency",
        "schema_version": 1,
        "status": "NOT_RUN",
        "reason": reason,
        "base_url": config.embedding.base_url,
        "model": config.embedding.model,
        "health_check": health,
        "started_at_utc": utc_iso(),
        "finished_at_utc": utc_iso(),
        "output_path": str(output_path),
        "environment": environment_info(),
        "gpu": collect_gpu_metrics(),
        "samples": {},
        "workloads": [],
        "cold_vs_warm": {},
        "concurrency_sweep": [],
        "note": "No latency, throughput or payload numbers were produced.",
    }


async def _run(config: AppConfig, *, concurrency: int, requests: int,
               output: str | None) -> dict[str, Any]:
    output_path = resolve_output("embedding", output)
    started_at = utc_iso()
    embedding_config = config.embedding
    max_level = max(CONCURRENCY_LEVELS)
    gate = max(1, embedding_config.concurrency, concurrency, max_level)
    # The production client's semaphore would otherwise cap the sweep at
    # embedding.concurrency; widen only the benchmark's client gate.
    effective_config = embedding_config.model_copy(update={"concurrency": gate})
    client = EmbeddingClient(effective_config)
    gpu_samples: list[dict[str, Any]] = []
    gpu_stop = asyncio.Event()
    sampler_task = asyncio.create_task(_gpu_sampler(gpu_samples, gpu_stop))

    health: dict[str, Any] = {
        "checked": False,
        "ok": None,
        "error": None,
        "duration_ms": None,
    }
    workloads: list[dict[str, Any]] = []
    raw_samples: dict[str, list[dict[str, Any]]] = {}
    sweep_summaries: list[dict[str, Any]] = []
    cold_sample: dict[str, Any] | None = None
    warmup_sample: dict[str, Any] | None = None
    probe_error: str | None = None
    server_info: dict[str, Any] = {
        "base_url": embedding_config.base_url,
        "configured_model": embedding_config.model,
        "max_image_pixels": embedding_config.max_image_pixels,
        "normalize": embedding_config.normalize,
        "timeout_seconds": embedding_config.timeout_seconds,
        "client_concurrency_gate": gate,
        "configured_concurrency": embedding_config.concurrency,
        "model_info": None,
        "dimension": None,
        "fingerprint": None,
    }

    try:
        health_started = time.perf_counter()
        try:
            healthy = await client.health_check()
            health.update({
                "checked": True,
                "ok": bool(healthy),
                "duration_ms": round((time.perf_counter() - health_started) * 1000.0, 3),
            })
        except Exception as exc:  # noqa: BLE001 - health is best effort
            health.update({
                "checked": True,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "duration_ms": round((time.perf_counter() - health_started) * 1000.0, 3),
            })

        cold_text = "cold start dimension probe — recall embedding benchmark"
        cold_sample = await _timed_call(
            lambda: client.embed_text(cold_text, interactive=True),
            {"kind": "cold_start", "text_chars": len(cold_text),
             "request_bytes": _text_request_bytes(embedding_config.model, cold_text)},
        )
        if not cold_sample["ok"]:
            probe_error = cold_sample["error"]
            reason = probe_error
            payload = _not_run_payload(config, reason=reason, health=health,
                                       output_path=output_path)
            payload["started_at_utc"] = started_at
            write_json(output_path, payload)
            print("NOT RUN (embedding server unreachable)")
            print(f"  base_url: {embedding_config.base_url}")
            print(f"  reason:   {reason}")
            print(f"  JSON:     {output_path}")
            return payload

        server_info["dimension"] = client.dimension
        try:
            server_info["fingerprint"] = asdict(client.fingerprint())
        except EmbeddingError:
            server_info["fingerprint"] = None
        try:
            server_info["model_info"] = await client.model_info()
        except Exception:  # noqa: BLE001 - optional introspection
            server_info["model_info"] = None

        warmup_text = "warm up the embedding connection"
        warmup_sample = await _timed_call(
            lambda: client.embed_text(warmup_text, interactive=True),
            {"kind": "warmup", "text_chars": len(warmup_text),
             "request_bytes": _text_request_bytes(embedding_config.model, warmup_text)},
        )

        image_requests = max(3, requests // 2)
        prepared_images: dict[tuple[int, int], dict[str, Any]] = {}
        for width, height in RESOLUTIONS:
            image = _make_image(width, height)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            png_bytes = buffer.getvalue()
            prepared = prepare_image(png_bytes, embedding_config.max_image_pixels)
            prepared_images[(width, height)] = {
                "png_bytes": png_bytes,
                "prepared": prepared,
                "png_size_bytes": len(png_bytes),
            }

        # 1. Text baseline at the requested concurrency (warm requests).
        text_name = f"text_conc_{concurrency}"
        texts = TEXT_QUERIES

        async def text_call(index: int) -> list[float]:
            return await client.embed_text(
                texts[index % len(texts)], interactive=True
            )

        def text_meta(index: int) -> dict[str, Any]:
            text = texts[index % len(texts)]
            return {
                "kind": "text",
                "text_chars": len(text),
                "request_bytes": _text_request_bytes(embedding_config.model, text),
            }

        summary, samples, _ = await _run_workload(
            name=text_name, count=requests, concurrency=concurrency,
            make_call=text_call, make_metadata=text_meta, is_image=False,
        )
        workloads.append(summary)
        raw_samples[text_name] = samples

        # 2. Image-only and image+OCR workloads.
        for width, height in RESOLUTIONS:
            entry = prepared_images[(width, height)]
            png_bytes = entry["png_bytes"]
            prepared = entry["prepared"]
            for ocr_length in OCR_LENGTHS:
                ocr_text = _make_ocr_text(ocr_length)
                name = f"image_{width}x{height}_ocr{ocr_length}"

                async def image_call(index: int, png=png_bytes,
                                     text=ocr_text) -> list[float]:
                    return await client.embed_snapshot(
                        png, text, interactive=False
                    )

                def image_meta(index: int, text=ocr_text, prep=prepared,
                               w=width, h=height, length=ocr_length) -> dict[str, Any]:
                    return {
                        "kind": "image_ocr" if length else "image_only",
                        "original_width": w,
                        "original_height": h,
                        "prepared_width": prep.width,
                        "prepared_height": prep.height,
                        "image_jpeg_bytes": len(prep.jpeg_bytes),
                        "ocr_chars": length,
                        "request_bytes": _image_request_bytes(
                            embedding_config.model, prep.jpeg_bytes, text
                        ),
                    }

                summary, samples, _ = await _run_workload(
                    name=name, count=image_requests, concurrency=1,
                    make_call=image_call, make_metadata=image_meta, is_image=True,
                )
                summary["prepared_image"] = {
                    "original_width": width,
                    "original_height": height,
                    "prepared_width": prepared.width,
                    "prepared_height": prepared.height,
                    "jpeg_bytes": len(prepared.jpeg_bytes),
                    "png_bytes": entry["png_size_bytes"],
                    "max_image_pixels": embedding_config.max_image_pixels,
                    "note": (
                        "EmbeddingClient.prepare_image downscales to max_image_pixels "
                        "before sending, so larger resolutions may share a payload size."
                    ),
                }
                workloads.append(summary)
                raw_samples[name] = samples

        # 3. Text concurrency sweep.
        for level in CONCURRENCY_LEVELS:
            async def sweep_call(index: int) -> list[float]:
                return await client.embed_text(
                    texts[index % len(texts)], interactive=True
                )

            def sweep_meta(index: int) -> dict[str, Any]:
                text = texts[index % len(texts)]
                return {
                    "kind": "text_sweep",
                    "text_chars": len(text),
                    "request_bytes": _text_request_bytes(embedding_config.model, text),
                }

            name = f"sweep_conc_{level}"
            summary, samples, _ = await _run_workload(
                name=name, count=requests, concurrency=level,
                make_call=sweep_call, make_metadata=sweep_meta, is_image=False,
            )
            sweep_summaries.append(summary)
            workloads.append(summary)
            raw_samples[name] = samples

        text_baseline = next(
            (summary for summary in workloads if summary["workload"] == text_name), None
        )
        cold_vs_warm = {
            "cold_request": cold_sample,
            "warmup_request": warmup_sample,
            "warm_text_latency": text_baseline["latency"] if text_baseline else {},
            "cold_over_warm_p50_ratio": (
                round(cold_sample["latency_ms"] / text_baseline["latency"]["p50_ms"], 4)
                if text_baseline and text_baseline["latency"]["p50_ms"] else None
            ),
            "note": (
                "cold is the first /v1/embeddings request after client construction "
                "(health check excluded); warm samples are the text baseline run."
            ),
        }

        all_samples = [sample for group in raw_samples.values() for sample in group]
        total_ok = sum(1 for sample in all_samples if sample.get("ok"))
        total_errors = len(all_samples) - total_ok
        overall_error_rate = total_errors / len(all_samples) if all_samples else None
        if total_ok == 0:
            status = "PARTIAL"
            status_note = (
                "The initial probe succeeded but every workload request failed; "
                "only the cold sample is real."
            )
        elif overall_error_rate is not None and overall_error_rate > 0.25:
            status = "PARTIAL"
            status_note = (
                f"{total_errors}/{len(all_samples)} workload requests failed; "
                "successful samples and the error rate are reported as measured."
            )
        else:
            status = "OK"
            status_note = "All reported numbers come from real server responses."

        payload: dict[str, Any] = {
            "benchmark": "embedding_latency",
            "schema_version": 1,
            "status": status,
            "status_note": status_note,
            "reason": None,
            "started_at_utc": started_at,
            "finished_at_utc": utc_iso(),
            "output_path": str(output_path),
            "params": {
                "concurrency": concurrency,
                "requests": requests,
                "image_requests_per_cell": image_requests,
                "resolutions": [f"{w}x{h}" for w, h in RESOLUTIONS],
                "ocr_lengths": list(OCR_LENGTHS),
                "concurrency_levels": list(CONCURRENCY_LEVELS),
                "workloads": {
                    "text": "EmbeddingClient.embed_text, interactive=True",
                    "images": "EmbeddingClient.embed_snapshot, interactive=False",
                    "sweep": "EmbeddingClient.embed_text, interactive=True",
                },
            },
            "server": server_info,
            "health_check": health,
            "environment": environment_info(),
            "gpu": _gpu_document(gpu_samples),
            "cold_vs_warm": cold_vs_warm,
            "summary": {
                "workloads": len(workloads),
                "samples": len(all_samples),
                "ok": total_ok,
                "errors": total_errors,
                "error_rate": round(overall_error_rate, 4) if overall_error_rate is not None else None,
                "note": "Requests/s and images/s are wall-clock rates per workload.",
            },
            "workloads": workloads,
            "concurrency_sweep": sweep_summaries,
            "samples": raw_samples,
        }
        write_json(output_path, payload)
        _print_table(workloads)
        print(
            f"\nCold start: {cold_sample['latency_ms']:.2f} ms; "
            f"warm text p50: {_num(text_baseline['latency']['p50_ms']) if text_baseline else 'n/a'} ms"
        )
        gpu = payload["gpu"]
        available = [sample for sample in gpu["samples"] if sample.get("available")]
        if available:
            first = available[0]
            print(
                "GPU (amd-smi): utilization="
                f"{first.get('utilization_percent')} %, "
                f"VRAM={first.get('vram_used_mb')}/{first.get('vram_total_mb')} MB, "
                f"power={first.get('power_w')} W"
            )
        else:
            print("GPU (amd-smi): no metrics available (fields null)")
        print(f"\nJSON written to {output_path}")
        return payload
    except Exception as exc:  # noqa: BLE001 - benchmark boundary
        payload = {
            "benchmark": "embedding_latency",
            "schema_version": 1,
            "status": "ERROR",
            "reason": f"{type(exc).__name__}: {exc}",
            "base_url": embedding_config.base_url,
            "model": embedding_config.model,
            "started_at_utc": started_at,
            "finished_at_utc": utc_iso(),
            "output_path": str(output_path),
            "traceback": traceback.format_exc(limit=8),
            "samples": {},
            "workloads": [],
        }
        write_json(output_path, payload)
        print(f"embedding_latency: ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return payload
    finally:
        gpu_stop.set()
        try:
            await asyncio.wait_for(sampler_task, timeout=10)
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            sampler_task.cancel()
        await client.close()


async def run_benchmark(config: AppConfig, *, concurrency: int = 1, requests: int = 20,
                        output=None):
    """Async CLI entry point; signature is fixed by ``recall benchmark embedding``."""
    return await _run(config, concurrency=concurrency, requests=requests, output=output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure embedding latency/throughput against the real server"
    )
    parser.add_argument("--concurrency", type=int, default=1,
                        help="concurrency for the text baseline (default: 1)")
    parser.add_argument("--requests", type=int, default=20,
                        help="samples per workload / concurrency level (default: 20)")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: benchmarks/results/embedding_<utc>.json)")
    parser.add_argument("--config", default=None, help="optional Recall YAML config")
    args = parser.parse_args(argv)
    if args.concurrency < 1 or args.requests < 1:
        parser.error("--concurrency and --requests must be positive")
    config = load_config(args.config)
    payload = asyncio.run(_run(config, concurrency=args.concurrency,
                               requests=args.requests, output=args.output))
    if payload["status"] == "NOT_RUN":
        return 0
    return 0 if payload["status"] in ("OK", "PARTIAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
