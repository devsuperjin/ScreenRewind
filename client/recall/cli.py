"""Recall command line interface (shares all business logic with the UI)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from recall import __version__
from recall.config import ConfigError, AppConfig, load_config, write_default_config
from recall.embedding.client import EmbeddingError
from recall.utils.logging import setup_logging
from recall.utils.paths import (
    config_dir,
    data_dir,
    default_config_path,
    log_path,
    socket_path,
    state_dir,
)
from recall.utils.timeutil import now_ms

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _load(args) -> AppConfig:
    try:
        return load_config(getattr(args, "config", None))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR) from exc


def _build_facade(config: AppConfig, *, with_backend: bool = False):
    from recall.service.facade import Recall

    return Recall(config, backend=None if not with_backend else _make_backend(config))


def _make_backend(config: AppConfig):
    from recall.capture.backend import CaptureBackendUnavailable, create_backend

    try:
        return create_backend(config.capture.backend)
    except CaptureBackendUnavailable:
        return None


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------
def cmd_doctor(args) -> int:
    setup_logging("WARNING", quiet=True)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str, level: str = "FAIL") -> None:
        checks.append({"check": name, "status": "PASS" if ok else level, "detail": detail})

    version = sys.version_info
    add("python", version >= (3, 11), f"{version.major}.{version.minor}.{version.micro}",
        "FAIL")
    for module in ("httpx", "yaml", "numpy", "PIL", "lancedb", "PySide6", "rapidocr_onnxruntime"):
        try:
            __import__(module)
            add(f"dependency:{module}", True, "importable")
        except Exception as exc:  # noqa: BLE001
            add(f"dependency:{module}", False, f"{type(exc).__name__}: {exc}", "WARN")

    try:
        config = load_config(args.config)
        add("config", True, str(Path(args.config) if args.config else default_config_path()))
    except ConfigError as exc:
        add("config", False, str(exc))
        config = AppConfig()

    try:
        config.data_path().mkdir(parents=True, exist_ok=True)
        probe = config.data_path() / ".write-test"
        probe.write_text("ok")
        probe.unlink()
        add("data-dir", True, str(config.data_path()))
    except OSError as exc:
        add("data-dir", False, f"{config.data_path()}: {exc}")

    from recall.capture.backend import detect_backend_kind, detect_session

    session = detect_session()
    kind = detect_backend_kind()
    add("desktop-session", bool(kind), f"{session} -> backend={kind or 'none'}", "WARN")
    if kind:
        try:
            from recall.capture.backend import create_backend

            backend = create_backend(kind)
            add("capture-backend", True, f"{kind} backend constructible")
            if args.capture_test:
                backend.initialize()
                frames = backend.capture()
                backend.close()
                add("capture-smoke", bool(frames), f"{len(frames)} frame(s), "
                    f"{frames[0].width}x{frames[0].height}" if frames else "no frames", "WARN")
        except Exception as exc:  # noqa: BLE001
            add("capture-backend", False, f"{type(exc).__name__}: {exc}", "WARN")

    gpu_info = _gpu_diagnostics()
    add("amd-gpu", gpu_info["available"], gpu_info["summary"], "WARN")

    try:
        from recall.service.facade import Recall

        facade = Recall(config)
        try:
            schema = facade.db.schema_version()
            add("database", schema >= 1, f"schema v{schema}, {facade.storage_stats()['snapshots']} snapshots")
        finally:
            facade.close()
    except Exception as exc:  # noqa: BLE001
        add("database", False, f"{type(exc).__name__}: {exc}")

    async def check_embedding() -> None:
        from recall.embedding.client import EmbeddingClient

        client = EmbeddingClient(config.embedding)
        try:
            healthy = await client.health_check()
            detail = config.embedding.base_url
            if healthy:
                try:
                    vector = await client.embed_text("doctor probe")
                    detail += f", dimension={len(vector)}"
                except EmbeddingError as exc:
                    detail += f", embedding failed: {exc}"
            add("embedding-server", healthy, detail, "WARN")
        finally:
            await client.close()

    asyncio.run(check_embedding())
    payload = {
        "ok": all(c["status"] != "FAIL" for c in checks),
        "checks": checks,
        "paths": {
            "config": str(default_config_path()),
            "data": str(data_dir()),
            "state": str(state_dir()),
            "socket": str(socket_path()),
            "log": str(log_path()),
        },
    }
    if args.json:
        _print_json(payload)
    else:
        for check in checks:
            print(f"[{check['status']:4}] {check['check']}: {check['detail']}")
        print("\nOK" if payload["ok"] else "\nFAILED")
    return EXIT_OK if payload["ok"] else EXIT_ERROR


def _gpu_diagnostics() -> dict:
    device = Path("/dev/kfd").exists()
    dri = list(Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").exists() else []
    rocminfo = shutil.which("rocminfo")
    summary = []
    gfx = None
    if rocminfo:
        try:
            out = subprocess.run([rocminfo], capture_output=True, text=True, timeout=15)
            for line in out.stdout.splitlines():
                if "gfx" in line and "Name:" in line:
                    gfx = line.split(":", 1)[-1].strip()
                    break
        except (OSError, subprocess.SubprocessError):
            pass
    summary.append(f"kfd={'yes' if device else 'no'}")
    summary.append(f"render_nodes={len(dri)}")
    if gfx:
        summary.append(f"gfx={gfx}")
    summary.append(f"rocminfo={'present' if rocminfo else 'missing'}")
    return {"available": device and bool(dri), "summary": ", ".join(summary), "gfx": gfx}


# ---------------------------------------------------------------------------
# init / config
# ---------------------------------------------------------------------------
def cmd_init(args) -> int:
    path = Path(args.config) if args.config else default_config_path()
    try:
        target = write_default_config(path, overwrite=args.force)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    config = load_config(target)
    data = config.data_path()
    data.mkdir(parents=True, exist_ok=True)
    try:
        data.chmod(0o700)
    except OSError:
        pass
    from recall.storage.db import Database

    db = Database(data / "metadata.db")
    db.close()
    print(f"config:  {target}")
    print(f"data:    {data}")
    print("next:    recall service start   (grant consent in the UI or with `recall consent`)")
    return EXIT_OK


def cmd_config(args) -> int:
    config = _load(args)
    if args.action == "path":
        print(Path(args.config) if args.config else default_config_path())
    else:
        from recall.config import config_to_yaml

        print(config_to_yaml(config), end="")
    return EXIT_OK


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------
def cmd_service(args) -> int:
    from recall.service import lifecycle

    if args.action == "_daemon":
        from recall.service.daemon import main as daemon_main

        return daemon_main(args.config)
    if args.action == "start":
        config = _load(args)
        if args.backend_mock:
            os.environ["RECALL_CAPTURE_BACKEND"] = "mock"
        result = lifecycle.start(config_path=args.config)
        if args.json:
            _print_json(result)
        elif result.get("started"):
            print(f"recall service started (pid {result.get('pid')})")
        else:
            print(f"error: service not started: {result.get('reason')}", file=sys.stderr)
        return EXIT_OK if result.get("started") else EXIT_ERROR
    if args.action == "stop":
        result = lifecycle.stop()
        if args.json:
            _print_json(result)
        else:
            print("recall service stopped" if result["stopped"] else "recall service was not running")
        return EXIT_OK
    if args.action == "status":
        result = lifecycle.status()
        if args.json:
            _print_json(result)
        elif result.get("running"):
            print(f"running (pid {result.get('pid')}), paused={result.get('paused')}, "
                  f"pending={result.get('pending_tasks')}, backend={result.get('backend')}")
        else:
            print("not running")
        return EXIT_OK if result.get("running") else EXIT_ERROR
    if args.action in ("pause", "resume"):
        try:
            result = getattr(lifecycle, args.action)()
        except Exception as exc:  # noqa: BLE001
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        _print_json(result)
        return EXIT_OK
    return EXIT_USAGE


def cmd_consent(args) -> int:
    config = _load(args)
    facade = _build_facade(config)
    try:
        if args.revoke:
            facade.revoke_consent()
            print("consent revoked; capture paused")
        else:
            facade.grant_consent()
            print("consent granted: screenshots are captured locally and only "
                  "downscaled images + OCR text are sent to the configured "
                  f"embedding server ({config.embedding.base_url})")
    finally:
        facade.close()
    return EXIT_OK


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------
def cmd_capture(args) -> int:
    from recall.service import lifecycle

    if lifecycle.status().get("running"):
        result = lifecycle.capture_now()
        _print_json(result)
        return EXIT_OK
    config = _load(args)
    backend = _make_backend(config)
    if backend is None:
        print("error: no usable capture backend in this session", file=sys.stderr)
        return EXIT_ERROR
    facade = _build_facade(config, with_backend=True)
    try:
        if not facade.consent_granted():
            print("error: capture consent not granted (run `recall consent`)", file=sys.stderr)
            return EXIT_ERROR
        frames = backend.capture()
        count = 0
        for frame in frames:
            snapshot = asyncio.run(facade.capture.process_frame(frame))
            count += 1 if snapshot else 0
        _print_json({"frames": len(frames), "snapshots": count})
        return EXIT_OK
    finally:
        facade.close()


# ---------------------------------------------------------------------------
# embedding / index / storage
# ---------------------------------------------------------------------------
def cmd_embedding(args) -> int:
    config = _load(args)
    if args.action == "retry":
        from recall.storage.db import Database

        facade = _build_facade(config)
        try:
            count = facade.tasks.retry_failed()
            _print_json({"retried": count})
        finally:
            facade.close()
        return EXIT_OK
    from recall.service import lifecycle

    if lifecycle.status().get("running"):
        _print_json(lifecycle._client().call_sync("embedding_test"))
    else:
        facade = _build_facade(config)
        try:
            _print_json(asyncio.run(facade.test_embedding()))
        finally:
            facade.close()
    return EXIT_OK


def cmd_ocr(args) -> int:
    config = _load(args)
    from recall.service import lifecycle

    if args.action == "retry":
        if lifecycle.status().get("running"):
            _print_json(lifecycle._client().call_sync("ocr_retry",
                                                      {"limit": args.limit}))
        else:
            facade = _build_facade(config)
            try:
                _print_json(asyncio.run(facade.retry_failed_ocr(args.limit)))
            finally:
                facade.close()
        return EXIT_OK
    if lifecycle.status().get("running"):
        _print_json(lifecycle._client().call_sync("status")["stats"])
    else:
        facade = _build_facade(config)
        try:
            _print_json({"ocr_failures": facade.capture.stats.ocr_failures,
                         "pending_ocr": len(facade.metadata.list_ocr_pending())})
        finally:
            facade.close()
    return EXIT_OK


def cmd_index(args) -> int:
    config = _load(args)
    from recall.service import lifecycle

    if args.action == "rebuild":
        if lifecycle.status().get("running"):
            _print_json(lifecycle._client().call_sync("rebuild_index"))
        else:
            facade = _build_facade(config)
            try:
                _print_json(asyncio.run(facade.rebuild_index()))
            finally:
                facade.close()
        return EXIT_OK
    if lifecycle.status().get("running"):
        _print_json(lifecycle._client().call_sync("index_stats"))
    else:
        facade = _build_facade(config)
        try:
            _print_json(facade.index_stats())
        finally:
            facade.close()
    return EXIT_OK


def cmd_storage(args) -> int:
    config = _load(args)
    from recall.service import lifecycle

    method = "cleanup" if args.action == "cleanup" else "storage_stats"
    if lifecycle.status().get("running"):
        _print_json(lifecycle._client().call_sync(method))
        return EXIT_OK
    facade = _build_facade(config)
    try:
        result = facade.cleanup() if method == "cleanup" else facade.storage_stats()
        _print_json(result)
    finally:
        facade.close()
    return EXIT_OK


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def cmd_search(args) -> int:
    config = _load(args)
    from recall.models.search import SearchFilters
    from recall.service import lifecycle

    filters = SearchFilters(
        start_timestamp_ms=args.start, end_timestamp_ms=args.end, application=args.application
    )
    if lifecycle.status().get("running"):
        client = lifecycle._client()
        client.timeout = args.timeout
        try:
            results = client.call_sync("search", {
                "query": args.query,
                "top_k": args.top_k,
                "start_timestamp_ms": args.start,
                "end_timestamp_ms": args.end,
                "application": args.application,
            })
        except Exception as exc:  # noqa: BLE001
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
    else:
        facade = _build_facade(config)
        try:
            results = [r.to_dict() for r in asyncio.run(
                facade.search(args.query, top_k=args.top_k, filters=filters)
            )]
        except EmbeddingError as exc:
            print(f"error: embedding server unavailable: {exc}", file=sys.stderr)
            return EXIT_ERROR
        finally:
            facade.close()

    if args.json:
        _print_json(results)
        return EXIT_OK
    if not results:
        print("no results")
        return EXIT_OK
    from recall.utils.timeutil import format_local

    for item in results:
        print(f"{item['similarity']:.4f}  {format_local(item['timestamp_ms'])}  "
              f"{item.get('application') or '-'}  {item['snapshot_id']}")
        if args.show_text:
            preview = " ".join(item["ocr_text"].split())[:160]
            print(f"        {preview}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# benchmarks
# ---------------------------------------------------------------------------
def cmd_benchmark(args) -> int:
    config = _load(args)
    if args.kind == "embedding":
        from benchmarks.embedding_latency import run_benchmark

        asyncio.run(run_benchmark(config, concurrency=args.concurrency,
                                  requests=args.requests, output=args.output))
    elif args.kind == "vector-search":
        from benchmarks.vector_search import run_benchmark as run_vector

        run_vector(config, sizes=args.sizes, output=args.output)
    else:
        from benchmarks.retrieval_accuracy import run_benchmark as run_retrieval

        asyncio.run(run_retrieval(config, top_k=args.top_k, output=args.output))
    return EXIT_OK


# ---------------------------------------------------------------------------
# ui
# ---------------------------------------------------------------------------
def cmd_ui(args) -> int:
    config = _load(args)
    from recall.ui.app import main as ui_main

    return ui_main(config, config_path=args.config)


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recall", description="Recall — local semantic desktop memory")
    parser.add_argument("--version", action="version", version=f"recall {__version__}")
    parser.add_argument("--config", help="path to config.yaml", default=None)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="check environment, dependencies and server")
    p_doctor.add_argument("--capture-test", action="store_true",
                          help="also capture a real frame (may trigger a portal prompt)")
    p_doctor.set_defaults(func=cmd_doctor)

    p_init = sub.add_parser("init", help="write default config and create data directory")
    p_init.add_argument("--force", action="store_true", help="overwrite existing config")
    p_init.set_defaults(func=cmd_init)

    p_ui = sub.add_parser("ui", help="open the desktop UI")
    p_ui.set_defaults(func=cmd_ui)

    p_service = sub.add_parser("service", help="background capture service")
    service_sub = p_service.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("start", "start the background service"),
        ("stop", "stop the background service"),
        ("status", "show service status"),
        ("pause", "pause capture"),
        ("resume", "resume capture"),
        ("_daemon", argparse.SUPPRESS),
    ):
        sp = service_sub.add_parser(action, help=help_text)
        if action == "start":
            sp.add_argument("--backend-mock", action="store_true", help=argparse.SUPPRESS)
    p_service.set_defaults(func=cmd_service)

    p_consent = sub.add_parser("consent", help="grant or revoke capture consent")
    p_consent.add_argument("--revoke", action="store_true")
    p_consent.set_defaults(func=cmd_consent)

    p_capture = sub.add_parser("capture", help="capture control")
    capture_sub = p_capture.add_subparsers(dest="action", required=True)
    capture_sub.add_parser("now", help="capture one frame immediately")
    p_capture.set_defaults(func=cmd_capture)

    p_embedding = sub.add_parser("embedding", help="embedding server helpers")
    embedding_sub = p_embedding.add_subparsers(dest="action", required=True)
    embedding_sub.add_parser("test", help="test connection and embedding")
    embedding_sub.add_parser("retry", help="retry failed embedding tasks")
    p_embedding.set_defaults(func=cmd_embedding)

    p_ocr = sub.add_parser("ocr", help="local OCR maintenance")
    ocr_sub = p_ocr.add_subparsers(dest="action", required=True)
    ocr_sub.add_parser("status", help="OCR failure/pending counters")
    ocr_retry = ocr_sub.add_parser("retry", help="retry snapshots whose OCR failed")
    ocr_retry.add_argument("--limit", type=int, default=50)
    p_ocr.set_defaults(func=cmd_ocr)

    p_index = sub.add_parser("index", help="vector index maintenance")
    index_sub = p_index.add_subparsers(dest="action", required=True)
    index_sub.add_parser("stats", help="index statistics")
    index_sub.add_parser("rebuild", help="rebuild the index for the current model")
    p_index.set_defaults(func=cmd_index)

    p_storage = sub.add_parser("storage", help="storage maintenance")
    storage_sub = p_storage.add_subparsers(dest="action", required=True)
    storage_sub.add_parser("stats", help="storage statistics")
    storage_sub.add_parser("cleanup", help="apply retention, quota and orphan cleanup")
    p_storage.set_defaults(func=cmd_storage)

    p_search = sub.add_parser("search", help="semantic search over snapshots")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=None)
    p_search.add_argument("--start", type=int, default=None, help="start timestamp (epoch ms)")
    p_search.add_argument("--end", type=int, default=None, help="end timestamp (epoch ms)")
    p_search.add_argument("--application", default=None)
    p_search.add_argument("--show-text", action="store_true")
    p_search.add_argument("--timeout", type=float, default=120.0)
    p_search.set_defaults(func=cmd_search)

    p_bench = sub.add_parser("benchmark", help="reproducible benchmarks")
    bench_sub = p_bench.add_subparsers(dest="kind", required=True)
    b_embed = bench_sub.add_parser("embedding", help="embedding latency/throughput")
    b_embed.add_argument("--concurrency", type=int, default=1)
    b_embed.add_argument("--requests", type=int, default=20)
    b_embed.add_argument("--output", default=None)
    b_vector = bench_sub.add_parser("vector-search", help="LanceDB search benchmark")
    b_vector.add_argument("--sizes", type=int, nargs="+", default=[10000])
    b_vector.add_argument("--output", default=None)
    b_retrieval = bench_sub.add_parser("retrieval", help="retrieval accuracy benchmark")
    b_retrieval.add_argument("--top-k", type=int, default=10)
    b_retrieval.add_argument("--output", default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_config = sub.add_parser("config", help="show effective configuration")
    config_sub = p_config.add_subparsers(dest="action", required=True)
    config_sub.add_parser("show")
    config_sub.add_parser("path")
    p_config.set_defaults(func=cmd_config)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command not in ("doctor", "ui"):
        setup_logging("WARNING", quiet=True)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
