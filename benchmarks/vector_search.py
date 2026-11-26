"""LanceDB vector-search benchmark with real vectors and real queries.

What is measured
----------------
* bulk upsert throughput through :class:`recall.storage.vector_store.VectorStore`
* exact (flat) cosine search latency over real LanceDB data
* IVF-PQ ANN index build time, on-disk index size and ANN search latency
* Recall@k of the ANN result set against the exact result set
* metadata-prefiltered search latency (timestamp range + application)

The corpus is reproducible Gaussian noise, L2-normalised FP32 vectors. Random
vectors exercise the storage/search code and let us compare ANN against exact
search, but they carry **no semantic meaning** and therefore say nothing about
retrieval quality on real screenshots.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from benchmarks._common import (
    collect_gpu_metrics,
    environment_info,
    latency_summary,
    make_workdir,
    resolve_output,
    utc_iso,
    write_json,
)
from recall.config import AppConfig, load_config
from recall.models.search import SearchFilters
from recall.storage.vector_store import VectorStore

DIMENSION = 768
N_QUERIES = 50
TOP_K = 10
BATCH_SIZE = 5000
UPSERT_SEED = 20260101
BASE_TIMESTAMP_MS = 1_700_000_000_000
APPLICATIONS = ("Terminal", "Chrome", "Code", "Files")


def _normalized(rng: np.random.Generator, count: int, dimension: int) -> np.ndarray:
    vectors = rng.standard_normal((count, dimension), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def _search_ids(store: VectorStore, query: list[float], top_k: int,
                filters: SearchFilters | None = None) -> list[str]:
    return [hit.snapshot_id for hit in store.search(query, top_k, filters)]


def _timed_searches(store: VectorStore, queries: Sequence[np.ndarray], top_k: int,
                    filters: SearchFilters | None = None, *,
                    warmup: int = 3) -> tuple[list[dict[str, Any]], list[list[str]]]:
    """Run warm-up queries, then time every real query.

    Returns per-query samples (latency + hit ids) and the hit-id lists.
    """
    for index in range(min(warmup, len(queries))):
        store.search(queries[index].tolist(), top_k, filters)

    samples: list[dict[str, Any]] = []
    hit_ids: list[list[str]] = []
    for index, query in enumerate(queries):
        started = time.perf_counter()
        ids = _search_ids(store, query.tolist(), top_k, filters)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        samples.append({"query_index": index, "latency_ms": round(elapsed_ms, 4),
                        "result_count": len(ids)})
        hit_ids.append(ids)
    return samples, hit_ids


def _recall_at_k(exact_ids: list[list[str]], approximate_ids: list[list[str]],
                 k: int) -> dict[str, Any]:
    per_query: list[float] = []
    for exact, approximate in zip(exact_ids, approximate_ids):
        relevant = set(exact[:k])
        if not relevant:
            continue
        found = len(relevant.intersection(approximate[:k]))
        per_query.append(found / len(relevant))
    return {
        "k": k,
        "mean": round(float(np.mean(per_query)), 6) if per_query else None,
        "per_query": [round(value, 6) for value in per_query],
        "queries_scored": len(per_query),
    }


def _directory_size(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _bench_one_size(*, config: AppConfig, size: int, dimension: int, n_queries: int,
                    top_k: int) -> dict[str, Any]:
    workdir = make_workdir(f"vector-{size}-")
    store = VectorStore(workdir / "vectors", dimension, fingerprint=f"bench-{dimension}")
    result: dict[str, Any] = {
        "size": size,
        "dimension": dimension,
        "top_k": top_k,
        "queries": n_queries,
        "seed": UPSERT_SEED + size,
        "query_seed": UPSERT_SEED + size + 1,
        "batch_size": BATCH_SIZE,
        "status": "OK",
        "error": None,
        "workdir": "temporary (removed after run)",
        "upsert": {},
        "exact_search": {},
        "ann": {},
        "prefilter_search": {},
    }
    started_utc = utc_iso()
    wall_started = time.perf_counter()
    try:
        rng = np.random.default_rng(result["seed"])
        generated = 0
        generation_seconds = 0.0
        upsert_seconds = 0.0
        batch_times: list[float] = []
        upsert_started = time.perf_counter()
        for start in range(0, size, BATCH_SIZE):
            count = min(BATCH_SIZE, size - start)
            gen_started = time.perf_counter()
            batch = _normalized(rng, count, dimension)
            generation_seconds += time.perf_counter() - gen_started
            records = [
                {
                    "snapshot_id": f"snap-{size}-{start + offset:08d}",
                    "timestamp_ms": BASE_TIMESTAMP_MS + (start + offset) * 1000,
                    "application": APPLICATIONS[(start + offset) % len(APPLICATIONS)],
                    "screen_id": "bench-screen",
                    "vector": batch[offset].tolist(),
                }
                for offset in range(count)
            ]
            batch_started = time.perf_counter()
            store.upsert(records)
            elapsed = time.perf_counter() - batch_started
            upsert_seconds += elapsed
            batch_times.append(round(elapsed * 1000.0, 4))
            generated += count
            del records, batch
        upsert_total_seconds = time.perf_counter() - upsert_started
        count = store.count()
        if count != size:
            raise RuntimeError(f"vector store contains {count} rows, expected {size}")

        stats_before = store.stats()
        pre_index_root_bytes = _directory_size(workdir / "vectors")

        result["upsert"] = {
            "rows": count,
            "seconds": round(upsert_seconds, 6),
            "rows_per_second": round(size / upsert_seconds, 3) if upsert_seconds else None,
            "total_seconds_including_generation": round(upsert_total_seconds, 6),
            "generation_seconds": round(generation_seconds, 6),
            "batch_count": len(batch_times),
            "batch_latency_ms": batch_times,
            "table_size_bytes_before_index": pre_index_root_bytes,
            "rows_verified": count,
        }

        query_rng = np.random.default_rng(result["query_seed"])
        queries = [_normalized(query_rng, 1, dimension)[0] for _ in range(n_queries)]

        exact_samples, exact_ids = _timed_searches(store, queries, top_k)
        exact_latencies = [sample["latency_ms"] for sample in exact_samples]
        result["exact_search"] = {
            "index_type": "flat (no ANN index)",
            "warmup_queries": min(3, n_queries),
            "latency": latency_summary(exact_latencies),
            "latency_samples_ms": exact_latencies,
            "queries": exact_samples,
            "hit_ids": exact_ids,
        }

        ann_enabled = False
        ann_build_seconds: float | None = None
        ann_error: str | None = None
        ann_samples: list[dict[str, Any]] = []
        ann_ids: list[list[str]] = []
        try:
            ann_started = time.perf_counter()
            store.create_ann_index()
            ann_build_seconds = round(time.perf_counter() - ann_started, 6)
            stats_after = store.stats()
            root_size_after = _directory_size(workdir / "vectors")
            ann_enabled = bool(stats_after.has_ann_index)
            if not ann_enabled:
                ann_error = (
                    "VectorStore.create_ann_index() returned without creating an index "
                    f"(rows={count}, requires at least 2560 with default partitions)"
                )
        except Exception as exc:  # noqa: BLE001 - report the real backend error
            stats_after = store.stats()
            root_size_after = _directory_size(workdir / "vectors")
            ann_error = f"{type(exc).__name__}: {exc}"
            ann_build_seconds = None

        if ann_enabled:
            # Re-checkout through the public API so queries use the new index.
            store._table = None  # noqa: SLF001 - force a fresh table handle after indexing
            store.count()
            ann_samples, ann_ids = _timed_searches(store, queries, top_k)
            ann_latencies = [sample["latency_ms"] for sample in ann_samples]
            recalls = {str(k): _recall_at_k(exact_ids, ann_ids, k)
                       for k in (1, 5, min(10, top_k))}
            result["ann"] = {
                "enabled": True,
                "index_type": "IVF_PQ (LanceDB create_index, cosine)",
                "build_seconds": ann_build_seconds,
                "parameters": {"num_partitions": 256, "num_sub_vectors": 32},
                "table_size_bytes": stats_after.size_bytes,
                "table_size_mb": round(stats_after.size_bytes / (1024 * 1024), 3),
                "root_size_bytes": root_size_after,
                "index_extra_bytes_hint": max(0, root_size_after - pre_index_root_bytes),
                "warmup_queries": min(3, n_queries),
                "latency": latency_summary(ann_latencies),
                "latency_samples_ms": ann_latencies,
                "queries": ann_samples,
                "hit_ids": ann_ids,
                "recall": recalls,
                "recall_at_10": recalls.get("10", {}).get("mean"),
                "error": None,
            }
        else:
            result["ann"] = {
                "enabled": False,
                "index_type": "IVF_PQ (LanceDB create_index, cosine)",
                "build_seconds": ann_build_seconds,
                "parameters": {"num_partitions": 256, "num_sub_vectors": 32},
                "table_size_bytes": stats_after.size_bytes,
                "table_size_mb": round(stats_after.size_bytes / (1024 * 1024), 3),
                "root_size_bytes": root_size_after,
                "index_extra_bytes_hint": max(0, root_size_after - pre_index_root_bytes),
                "latency": latency_summary([]),
                "recall_at_10": None,
                "error": ann_error,
            }

        half = size // 2
        filters = SearchFilters(
            start_timestamp_ms=BASE_TIMESTAMP_MS,
            end_timestamp_ms=BASE_TIMESTAMP_MS + half * 1000,
            application="Chrome",
        )
        prefilter_samples, prefilter_ids = _timed_searches(
            store, queries, top_k, filters
        )
        prefilter_latencies = [sample["latency_ms"] for sample in prefilter_samples]
        matching_rows = sum(
            1 for offset in range(size)
            if APPLICATIONS[offset % len(APPLICATIONS)] == "Chrome"
            and offset < half
        )
        result["prefilter_search"] = {
            "filter": {
                "start_timestamp_ms": filters.start_timestamp_ms,
                "end_timestamp_ms": filters.end_timestamp_ms,
                "application": filters.application,
            },
            "estimated_matching_rows": matching_rows,
            "selectivity": round(matching_rows / size, 6) if size else None,
            "warmup_queries": min(3, n_queries),
            "latency": latency_summary(prefilter_latencies),
            "latency_samples_ms": prefilter_latencies,
            "queries": prefilter_samples,
            "hit_ids": prefilter_ids,
            "mean_result_count": round(
                float(np.mean([sample["result_count"] for sample in prefilter_samples])), 3
            ),
        }

        result["total_seconds"] = round(time.perf_counter() - wall_started, 6)
        result["started_at_utc"] = started_utc
        result["finished_at_utc"] = utc_iso()
        result["disk_root_size_bytes"] = _directory_size(workdir / "vectors")
        return result
    except Exception as exc:  # noqa: BLE001 - surface the real failure in JSON
        result["status"] = "ERROR"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=8)
        result["total_seconds"] = round(time.perf_counter() - wall_started, 6)
        result["finished_at_utc"] = utc_iso()
        return result
    finally:
        store._table = None  # noqa: SLF001 - release file handles before deleting
        store._db = None  # noqa: SLF001
        gc.collect()
        shutil.rmtree(workdir, ignore_errors=True)


def _print_table(results: list[dict[str, Any]]) -> None:
    print()
    header = (
        f"{'rows':>8}  {'upsert_s':>8}  {'rows/s':>10}  {'exact p50':>9}  "
        f"{'exact p95':>9}  {'exact p99':>9}  {'ANN s':>7}  {'table MB':>8}  "
        f"{'ANN p50':>8}  {'ANN p95':>8}  {'ANN p99':>8}  {'R@10':>6}  "
        f"{'filter p50':>10}  {'filter p95':>10}  {'filter p99':>10}"
    )
    print(header)
    print("-" * len(header))
    for entry in results:
        if entry.get("status") != "OK":
            print(f"{entry.get('size', '?'):>8}  ERROR: {entry.get('error')}")
            continue
        upsert = entry["upsert"]
        exact = entry["exact_search"]["latency"]
        ann = entry["ann"]
        ann_latency = ann.get("latency", {})
        prefilter = entry["prefilter_search"]["latency"]
        recall = ann.get("recall_at_10")
        print(
            f"{entry['size']:>8}  {upsert['seconds']:>8.3f}  "
            f"{upsert['rows_per_second']:>10.1f}  "
            f"{_ms(exact['p50_ms']):>9}  {_ms(exact['p95_ms']):>9}  "
            f"{_ms(exact['p99_ms']):>9}  {_ms(ann.get('build_seconds')):>7}  "
            f"{_mb(ann.get('table_size_mb')):>8}  "
            f"{_ms(ann_latency.get('p50_ms')):>8}  {_ms(ann_latency.get('p95_ms')):>8}  "
            f"{_ms(ann_latency.get('p99_ms')):>8}  "
            f"{(f'{recall:.3f}' if recall is not None else 'n/a'):>6}  "
            f"{_ms(prefilter['p50_ms']):>10}  {_ms(prefilter['p95_ms']):>10}  "
            f"{_ms(prefilter['p99_ms']):>10}"
        )
    print("\nLatencies are milliseconds, measured against real LanceDB tables.")


def _ms(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def _mb(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1f}"


def _run(config: AppConfig, *, sizes: Sequence[int], output: str | None,
         dimension: int, n_queries: int, top_k: int) -> dict[str, Any]:
    output_path = resolve_output("vector_search", output)
    started = utc_iso()
    results: list[dict[str, Any]] = []
    for size in sizes:
        print(f"vector_search: building real LanceDB table with {size} rows "
              f"(dim={dimension}, queries={n_queries}, top_k={top_k}) ...")
        results.append(_bench_one_size(config=config, size=int(size), dimension=dimension,
                                       n_queries=n_queries, top_k=top_k))

    successes = sum(1 for entry in results if entry.get("status") == "OK")
    if successes == len(results):
        status = "OK"
    elif successes:
        status = "PARTIAL"
    else:
        status = "ERROR"

    payload: dict[str, Any] = {
        "benchmark": "vector_search",
        "schema_version": 1,
        "status": status,
        "started_at_utc": started,
        "finished_at_utc": utc_iso(),
        "output_path": str(output_path),
        "params": {
            "sizes": [int(size) for size in sizes],
            "dimension": dimension,
            "n_queries": n_queries,
            "top_k": top_k,
            "batch_size": BATCH_SIZE,
            "seed": UPSERT_SEED,
            "note": (
                "dimension is fixed at 768 because the CLI does not pass --dim; "
                "reproducible Gaussian vectors are L2-normalised FP32; random vectors "
                "validate storage/search performance and ANN-vs-exact agreement only, "
                "not semantic accuracy."
            ),
            "index_parameters": {"num_partitions": 256, "num_sub_vectors": 32},
            "index_type": "IVF_PQ",
            "metric": "cosine",
        },
        "environment": environment_info(),
        "gpu": collect_gpu_metrics(),
        "results": results,
    }
    write_json(output_path, payload)
    _print_table(results)
    print(f"\nJSON written to {output_path}")
    if status != "OK":
        print("vector_search: at least one size failed; see JSON for details.", file=sys.stderr)
    return payload


def run_benchmark(config: AppConfig, *, sizes=(10000,), output=None):
    """CLI entry point with the exact signature expected by ``recall benchmark``.

    Dimension, query count and top-k are fixed so the CLI command is
    deterministic; use ``python -m benchmarks.vector_search`` to override them.
    """
    return _run(config, sizes=sizes, output=output, dimension=DIMENSION,
                n_queries=N_QUERIES, top_k=TOP_K)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LanceDB vector search benchmark (real vectors, real queries)"
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[10000],
                        help="table sizes to benchmark (default: 10000)")
    parser.add_argument("--dim", type=int, default=DIMENSION,
                        help=f"embedding dimension (default: {DIMENSION})")
    parser.add_argument("--queries", type=int, default=N_QUERIES,
                        help=f"number of real search queries (default: {N_QUERIES})")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"neighbours per query (default: {TOP_K})")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: benchmarks/results/vector_search_<utc>.json)")
    parser.add_argument("--config", default=None, help="optional Recall YAML config")
    args = parser.parse_args(argv)
    if args.dim < 1 or args.queries < 1 or args.top_k < 1:
        parser.error("--dim, --queries and --top-k must be positive")
    config = load_config(args.config)
    payload = _run(config, sizes=args.sizes, output=args.output, dimension=args.dim,
                   n_queries=args.queries, top_k=args.top_k)
    return 0 if payload["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
