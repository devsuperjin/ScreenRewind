# Recall benchmarks

These benchmarks exist to produce **measured** numbers for Recall, not plausible
ones. Every run writes a JSON document containing the raw samples and the
parameters that produced them. When a required external service is unavailable,
the result says `"status": "NOT_RUN"` together with the attempted endpoint and
the reason; no latency, throughput or accuracy numbers are invented.

All commands below assume the repository root and the environment note from
`AGENTS.md`:

```bash
cd ~/ScreenRewind
export UV_CACHE_DIR=/mnt/ai-workspace/screenrewind/uv-cache
```

## What is in this directory

| File | Purpose |
| --- | --- |
| `embedding_latency.py` | Real embedding-server latency / throughput / payload benchmark |
| `vector_search.py` | Real LanceDB upsert, exact search, IVF-PQ ANN and prefilter benchmark |
| `retrieval_accuracy.py` | Synthetic screenshot retrieval accuracy, image-only vs image+OCR |
| `system_resources.py` | Daemon or in-process CPU/RSS/OCR/capture/queue/storage/e2e metrics |
| `results/` | Checked-in JSON results plus the temporary workspace used during runs |

The CLI entry points are imported by `recall benchmark ...`; the same modules are
also runnable with `uv run python -m benchmarks.<name>`.

## 1. Embedding latency / throughput

```bash
uv run recall benchmark embedding --concurrency 1 --requests 20 \
    --output benchmarks/results/embedding_not_run.json

# equivalent direct invocation
uv run python -m benchmarks.embedding_latency --concurrency 1 --requests 20 \
    --output benchmarks/results/embedding_not_run.json
```

The benchmark talks only to `config.embedding.base_url` through the real
`EmbeddingClient`. It measures:

- text embeddings at the requested concurrency;
- image-only embeddings at 1280x720, 1920x1080 and 2560x1440;
- image + OCR-text embeddings at OCR lengths 0, 200 and 2000 characters;
- cold start (the first `/v1/embeddings` call after client construction) versus
  warm requests;
- a text concurrency sweep at 1, 2, 4 and 8;
- P50/P95/P99 latency, requests/s, images/s, JSON payload bytes, error rate;
- GPU utilization / VRAM / power from `amd-smi metric --json` when available.

Synthetic screenshots are rendered in memory with Pillow. They contain only
colored panels, bars and generic benchmark text; no user data is sent. The
client's `prepare_image` step may downscale large resolutions to
`config.embedding.max_image_pixels` (default 1,048,576 pixels), which is recorded
in every image workload.

**Result on this host:** `NOT_RUN`. There is no vLLM/ROCm embedding server on
port 8000, so the run wrote
`benchmarks/results/embedding_not_run.json`:

```json
{
  "status": "NOT_RUN",
  "reason": "EmbeddingUnavailable: embedding server unreachable: ConnectError",
  "base_url": "http://127.0.0.1:8000/v1",
  "note": "No latency, throughput or payload numbers were produced."
}
```

The command exits 0 for `NOT_RUN` (a skipped benchmark is not a crash), prints
`NOT RUN (embedding server unreachable)`, and leaves the JSON as evidence. To get
real numbers, start the server described in `server/README.md` and rerun.

## 2. Vector search (LanceDB)

```bash
uv run recall benchmark vector-search --sizes 10000 \
    --output /tmp/vs.json

# checked-in runs
uv run python -m benchmarks.vector_search --sizes 10000 \
    --output benchmarks/results/vector_search_10k.json
uv run python -m benchmarks.vector_search --sizes 100000 \
    --output benchmarks/results/vector_search_100k.json
```

Measurement setup:

- 768-dimensional reproducible Gaussian vectors, L2-normalised FP32
  (`numpy.random.default_rng(seed)`, seed `20260101 + size`);
- 50 independent random queries, `top_k=10`;
- real `recall.storage.vector_store.VectorStore` on a temporary directory under
  `benchmarks/results/tmp` (removed after the run);
- exact search before any index; then `VectorStore.create_ann_index()` with the
  production defaults (`IVF_PQ`, 256 partitions, 32 sub-vectors) and the same
  queries through the ANN index;
- Recall@10 = mean intersection of ANN top-10 with exact top-10;
- metadata prefilter: `application="Chrome"` AND first-half timestamp range
  (12.5% selectivity) through `SearchFilters`.

### Measured results (this host, 2026-11-26)

| rows | upsert s | upsert rows/s | exact p50 / p95 / p99 ms | ANN build s | table MB | ANN p50 / p95 / p99 ms | Recall@10 | prefilter p50 / p95 / p99 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.632 | 15,823 | 6.31 / 10.11 / 10.53 | 1.25 | 31.6 | 2.60 / 3.50 / 3.72 | 0.072 | 2.85 / 3.69 / 3.77 |
| 100,000 | 2.148 | 46,560 | 52.65 / 63.98 / 64.93 | 15.98 | 302.1 | 3.50 / 4.45 / 4.98 | 0.028 | 5.47 / 6.89 / 7.25 |

Raw JSON: [`vector_search_10k.json`](results/vector_search_10k.json) and
[`vector_search_100k.json`](results/vector_search_100k.json). Each contains all
latency samples, hit ids, filter selectivity, index sizes and the environment
snapshot. `table MB` is the on-disk table size; `index_extra_bytes_hint` in the
JSON estimates the bytes added by the index itself.

### How to read this — random vectors are not semantic accuracy

The corpus is Gaussian noise. It has no semantic clusters, no repeated content
and no relationship to screenshots. It is excellent for exercising the storage
engine, measuring real latency and checking that ANN and exact search agree; it
is **not** evidence of retrieval quality. In 768-dimensional Gaussian data the
nearest neighbours are only marginally closer than everything else, so IVF-PQ
partitioning and 24-dimensional sub-vector quantisation lose most of the true
top-10. The low Recall@10 above is the honest, expected result for this
distribution. It says nothing about how the real model's screenshot embeddings
(themselves clustered and lower-rank) will behave.

Similarly, the ANN speedup here is a real property of the index and dataset, not
a promise for a particular production corpus. To make claims about semantic
retrieval quality, run `retrieval_accuracy.py` against the real model.

## 3. Retrieval accuracy (image-only vs image+OCR)

```bash
uv run recall benchmark retrieval --top-k 10 \
    --output benchmarks/results/retrieval_not_run.json
```

The benchmark renders eight synthetic 1280x800 screenshots with Pillow:

1. Jenkins terminal with `GPU initialization error code 0x1F` and a HIP/ROCm error;
2. Python source code implementing scaled dot-product attention;
3. GitHub Actions page with a failed integration job and pytest logs;
4. browser documentation for `POST /v1/embeddings`;
5. PDF-like Transformer paper page with encoder/decoder figure;
6. architecture diagram of capture → OCR → embedding → LanceDB → retrieval;
7. file manager listing screenshot/PDF files;
8. AMD GPU monitoring dashboard.

Ten Chinese/English queries map to ground-truth fixtures. Both passes use the
same `EmbeddingClient` and the same model:

- **image-only**: `embed_snapshot(png, "")`;
- **image+OCR**: `embed_snapshot(png, ocr_text)` where `ocr_text` is real
  RapidOCR output. If OCR returns empty or fails, the known synthetic caption is
  used **and the fallback is recorded per fixture** (`ocr.fixtures.*.fallback`,
  `fallback_reason`, `raw_text`). It is never silently substituted.

Metrics are Recall@1/5/10 and MRR for each pass, plus the image+OCR delta.
Query/document embeddings are L2-normalised and ranked by cosine similarity.

**Result on this host:** `NOT_RUN` because the same embedding server is
unreachable. See `benchmarks/results/retrieval_not_run.json`; no accuracy numbers
were produced. The fixture code and real OCR path were exercised separately
during implementation (RapidOCR read all eight fixtures in roughly 0.4–1.4 s
each), but that is not a retrieval measurement.

## 4. System resources

```bash
uv run python -m benchmarks.system_resources --duration 10 --interval 2
```

Mode is detected automatically and always recorded:

- **daemon**: if `$XDG_RUNTIME_DIR/recall/recall.pid` points at a live Recall
  process, sample `/proc/<pid>` (CPU/RSS/threads), query the IPC socket for
  queue/storage status, and read recent OCR and end-to-end latency rows from
  SQLite. The daemon does not expose per-capture latency, so that field is `null`.
- **inprocess_mock_capture**: otherwise run the real `CaptureService` with the
  mock capture backend, real RapidOCR, real task queue/storage and a real
  embedding server if one is reachable. A temporary data directory is removed
  afterwards. The mock frames are synthetic but the OCR, queue and storage paths
  are real.

Measured fields: process CPU %, RSS, OCR latency, capture latency, screenshot
storage growth, embedding queue depth, failed task count/state, and
end-to-end indexing latency. CPU is parsed from `/proc/<pid>/stat`, RSS from
`/proc/<pid>/status` (no `psutil`).

### Measured result on this host (2026-11-26)

`benchmarks/results/system_resources_10s.json` — mode `inprocess_mock_capture`,
status `OK`, embedding server unavailable:

| Metric | Result |
| --- | --- |
| duration / samples | 10.0 s / 5 |
| CPU % (mean / max, one core) | 664.57 / 687.63 |
| CPU % normalised (mean / max) | 20.77 / 21.49 (÷ 32 CPUs) |
| RSS MB (mean / max) | 293.81 / 295.15 |
| OCR p50 / p95 ms (real RapidOCR) | 418.90 / 431.95 |
| capture p50 / p95 ms (mock render) | 3.79 / 4.21 |
| embedding queue depth (mean / max) | 3.00 / 5 |
| failed tasks (state / worker) | 0 / 0 |
| storage growth, `storage_stats` bytes | 48,422 (4,840 B/s) |
| storage growth, directory bytes | 402,742 |
| end-to-end indexing p50 / p95 | `null` / `null` (0 samples) |

Interpretation caveats:

- CPU percentages are process-wide relative to one core; 664% means OCR used
  roughly 6–7 cores on this 32-thread APU. The per-sample normalised values are
  also in the JSON.
- Capture latency is mock frame rendering, not X11/Wayland screen grabbing.
- `storage_stats` counts originals + vectors + the main SQLite file; the
  directory total additionally includes thumbnails and SQLite WAL files.
- With no embedding server, the queue grows and no task reaches `DONE`; the
  end-to-end latency object is therefore an empty, explicitly `null` result,
  not a fabricated delay. `failed_tasks` stays 0 because the worker cannot even
  claim tasks while the server probe fails; the embedding error is recorded
  under `embedding.error`.

## 5. Running the CLI from this checkout

The `benchmarks` package is included in the installed distribution
(`[tool.hatch.build.targets.wheel] packages = ["client/recall", "benchmarks"]`),
so the console script imports it without path hacks:

```bash
uv run recall benchmark vector-search --sizes 10000 --output /tmp/vs.json
```

The direct `uv run python -m benchmarks.<name>` commands also work from the
repository root.

## Interpreting status values

- `OK` — the requested measurements ran; every number comes from a real
  response/backend.
- `PARTIAL` — some requests or a pass failed; the error rate and failed pieces
  are recorded. There is no silent retry or invented substitute.
- `NOT_RUN` — a required external service was unreachable, so no metrics were
  produced. The attempted `base_url` and reason are recorded.
- `ERROR` — the benchmark itself raised; the traceback is stored in JSON.

A `SKIP`/`NOT_RUN` is never a PASS.

## Reproducibility and cleanup

- Vector seeds and query seeds are fixed and stored in JSON.
- Retrieval fixtures are deterministically rendered; SHA-256 of every PNG is in
  the JSON.
- Every run cleans its own `benchmarks/results/tmp/<unique>/` directory. If an
  interrupted run leaves one behind, it is safe to delete it.
- Results are machine-specific. Do not compare numbers across different CPUs,
  storage devices or background load without recording that context; the JSON
  includes Python/library versions, CPU count and platform.
- `benchmarks/results/` is intentionally checked in so a reader can inspect raw
  samples, not just the summary tables above.
