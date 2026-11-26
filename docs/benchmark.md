# Benchmark Methodology and Results

Benchmarks in this repository **only report measurements they actually took**.
When the embedding server or GPU is unavailable, a benchmark writes
`"status": "NOT_RUN"` with the reason instead of inventing numbers.

## 1. Embedding latency / throughput

```bash
uv run recall benchmark embedding --concurrency 1 --requests 20 \
    --output benchmarks/results/embedding.json
```

Measures against the real configured server:

- text embedding, image-only, image + OCR (joint);
- several image resolutions and OCR text lengths;
- concurrency 1/2/4/8;
- cold start vs warmed-up model;
- P50/P95/P99 latency, requests/s, images/s, payload bytes, error rate;
- GPU utilization / VRAM / power only when `amd-smi` provides them.

Decode tokens/s is intentionally **not** reported: the pooling model performs no
autoregressive decoding.

**Result on this host** (`benchmarks/results/embedding_real_2b.json`, real vLLM
ROCm container, `Qwen/Qwen3-VL-Embedding-2B`, bfloat16, max-model-len 8192):

| Workload | n | p50 (ms) | p95 (ms) | p99 (ms) | req/s | payload |
| --- | --- | --- | --- | --- | --- | --- |
| text, concurrency 1 | 10 | 24.0 | 26.1 | 27.1 | 40.9 | 120 B |
| image 1280×720, OCR 0 | 5 | 42.7 | 291.7 | 341.0 | 9.5 img/s | 116 KB |
| image 1280×720, OCR 200 | 5 | 44.5 | 47.5 | 48.2 | 21.8 img/s | 117 KB |
| image 1280×720, OCR 2000 | 5 | 50.8 | 88.0 | 95.3 | 16.4 img/s | 118 KB |
| image 1920×1080, OCR 2000 | 5 | 87.8 | 119.3 | 125.4 | 10.6 img/s | 122 KB |
| image 2560×1440, OCR 2000 | 5 | 112.0 | 149.7 | 156.9 | 8.2 img/s | 121 KB |
| text, concurrency 2 / 4 / 8 | 10 each | 43.2 / 60.9 / 70.0 | 47.7 / 73.4 / 103.3 | 50.3 / 74.7 / 105.1 | 44.5 / 63.4 / 89.9 | 120 B |

Cold start 29.3 ms; warm text 24.0 ms; error rate 0 %. GPU utilization and power
are `null` because `amd-smi` does not expose them on this APU; VRAM is reported as
1736/2048 MB and is not a reliable figure for an APU with shared memory. Decode
tokens/s is not applicable (pooling model, no autoregressive decode).

## 2. Vector database

```bash
uv run recall benchmark vector-search --sizes 10000 100000 \
    --output benchmarks/results/vector_search.json
```

Measures on embedded LanceDB with reproducible random L2-normalized vectors:
bulk upsert throughput, exact cosine search latency (P50/P95/P99), ANN (IVF-PQ)
index build time and size, ANN search latency, Recall@10 of ANN vs exact,
metadata-prefiltered search, and correctness of distance→similarity mapping.

Random vectors validate performance and algorithm correctness only; they say
nothing about semantic retrieval quality.

Measured on this host (LanceDB 0.29.2, pyarrow 21.0.0, dimension 768, 50 queries,
top_k=10, exact search = flat, ANN = IVF_PQ 256 partitions / 32 sub-vectors):

| Vectors | Upsert rows/s | Exact p50 (ms) | Exact p95 (ms) | ANN build (s) | ANN p50 (ms) | ANN Recall@10 | Table size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10,000 | 15,823 | 6.31 | 10.11 | 1.25 | 2.60 | 0.072 | 32 MB |
| 100,000 | 46,560 | 52.65 | 63.98 | 15.98 | 3.50 | 0.028 | 302 MB |
| 1,000,000 | 56,034 | 334.29 | 461.52 | 22.30 | 3.93 | 0.012 | 3,010 MB |

Metadata-prefiltered exact search p50: 2.85 ms (10k), 5.47 ms (100k), 23.79 ms (1M).

Interpretation: IVF_PQ is 10–85× faster than exact search but has very poor
Recall@10 on random Gaussian vectors (quantization error dominates when there is no
semantic cluster structure). This is precisely why the MVP defaults to exact
search; do not enable ANN on a real corpus without measuring Recall@K on *real*
embeddings. Raw JSON: `benchmarks/results/vector_search_{10k,100k,1m}.json`.

System resources (mock-capture in-process load test, real RapidOCR, embedding
server offline): OCR p50 418.9 ms / p95 431.9 ms; capture p50 3.8 ms; RSS ~294 MB;
≈21% of 32 cores; queue depth mean 3; 0 failed tasks;
`benchmarks/results/system_resources_10s.json`.

## 3. Semantic retrieval accuracy

```bash
uv run recall benchmark retrieval --top-k 10 \
    --output benchmarks/results/retrieval.json
```

Builds a synthetic, non-sensitive fixture set (terminal, source code, CI/Jenkins,
browser, PDF, architecture diagram, file manager), runs the **same multimodal
model** twice — image-only and image+OCR joint — and reports Recall@1/5/10 and MRR
plus the OCR-fusion delta. It requires the real embedding server; otherwise it
reports `NOT_RUN`.

**Result on this host** (`benchmarks/results/retrieval_real_2b.json`, real
embedding server, 8 synthetic screens, 10 bilingual queries, RapidOCR-based OCR):

| Pass | R@1 | R@5 | R@10 | MRR |
| --- | --- | --- | --- | --- |
| image only | 0.800 | 1.000 | 1.000 | 0.883 |
| image + OCR | 0.800 | 1.000 | 1.000 | 0.883 |

OCR-fusion delta is 0.000 on this fixture set: the rendered text is part of the
image, so the vision encoder already sees it. This is a real measurement, not
evidence that OCR never helps (dense/low-contrast real screens may benefit).
These fixtures are synthetic; do not generalise the absolute numbers to real
desktop corpora.

## 4. System resources

```bash
uv run python -m benchmarks.system_resources --duration 10
```

Reports background CPU, RSS, OCR latency, capture latency, screenshot storage
growth, embedding queue depth, failed task count and end-to-end indexing latency,
using `/proc` (no extra dependency). When the daemon is not running it uses the
mock capture backend + real local OCR and labels the mode accordingly.

## Recording rules

1. Never fabricate GPU utilization, VRAM, latency or recall numbers.
2. Always record the model id/revision, vLLM version, ROCm version, image
   resolution/OCR length and concurrent request count with the results.
3. A skipped benchmark is reported as NOT RUN, including the reason.
4. Keep raw samples, not just aggregates, in the JSON output.
