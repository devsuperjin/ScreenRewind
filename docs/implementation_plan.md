# Implementation Plan

Milestones follow the delivery blueprint; each entry records what is implemented
and how it was verified. Hardware-dependent items are marked NOT RUN rather than
claimed.

## Milestone 0 — Bootstrap (done)

- Repo layout, `pyproject.toml` (uv, hatchling, pytest markers), `AGENTS.md`,
  README, default YAML config, `.env.example`, `.gitignore`.
- Python 3.12 venv, dependency versions pinned by `uv.lock`.
- Environment check: Python 3.12.3, AMD Ryzen AI MAX+ 395 / gfx1151, ROCm 7.2.1,
  GNOME Wayland (DISPLAY=:0 available via XWayland).

## Milestone 1 — Capture and OCR (done, Wayland verified live)

- `CaptureBackend` protocol; X11 (mss + EWMH) and mock backends; Wayland portal
  backend (ScreenCast + PipeWire/GStreamer, persistent restore token).
- Monotonic scheduler, bounded drop-oldest queue, per-screen change detection
  (exact hash → pHash → OCR text), keyframes.
- RapidOCR engine loaded once per worker thread, confidence filtering, bboxes,
  reading order, retry.
- Privacy filter: app/title exclusions, sensitive patterns, skip/redact with
  pixel + text redaction, screen-lock detection, consent gating.
- Snapshot storage (WebP + thumbnails) and SQLite metadata.
- Verified: unit tests, real OCR e2e test, daemon smoke run with mock backend and
  pending-task behaviour while the embedding server is offline.

## Milestone 2 — Embedding server & client (done)

- `EmbeddingClient` (httpx.AsyncClient) with text and image+OCR requests on the
  single `/v1/embeddings` endpoint, health check, model discovery.
- Response validation: finite values, non-zero norm, dimension consistency,
  FP32 storage, client-side L2 normalization.
- Fingerprint (model, revision, dimension, normalization, template versions).
- Error classification: retryable vs fatal, `Retry-After`, timeouts.
- Deployment artifacts: `server/launch.sh`, `server/compose.yaml` (real Docker Hub
  tag `vllm/vllm-openai-rocm:v0.33.0-rocm72`), `server/check_rocm.sh`,
  `server/smoke_test.py` (text/image/joint/cross-modal).
- Verified: client against a mock OpenAI-compatible server (unit/integration/e2e)
  **and against a real vLLM ROCm server**: Qwen3-VL-Embedding-8B, 4096-d,
  text/image/joint + cross-modal smoke PASS, GPU pytest tier 2 passed. Deployment
  uses the locally built ROCm image and ModelScope weights on
  `/mnt/ai_toolpartition` (see `server/README.md`).

## Milestone 3 — Vector storage & retrieval (done)

- LanceDB table per fingerprint with the specified schema, cosine distance,
  idempotent upsert, delete, metadata prefilter, exact search, optional IVF_PQ.
- Persistent embedding queue: leases, crash recovery, exponential backoff with
  jitter, max attempts, fatal-error handling, retry command.
- RetrievalEngine (query → same model → cosine top-k → metadata), similarity from
  distance, deleted snapshots excluded.
- Model isolation and `recall index rebuild`; deletion consistency across tables.
- Verified: unit tests for vector store and task store; integration tests for
  retrieval, worker offline/recovery, deletion; full e2e search.

## Milestone 4 — Desktop application (in progress, delegated)

- PySide6 app: Search, Timeline, Snapshot Viewer, Settings, system tray; async
  bridge; IPC integration with local fallback; consent UI.
- Core data/IPC surface is ready (`Recall` facade + `IPCServer` handlers).
- Verified by an offscreen smoke test (no display required) once complete.

## Milestone 5 — Optimization & delivery (partly done)

- Retention, quota, orphan cleanup (`recall storage cleanup`), storage stats.
- systemd user service, desktop entry, bootstrap/doctor/install scripts.
- Benchmarks: vector search really runs; embedding/retrieval-accuracy benchmark
  tools exist but report NOT_RUN without a server.
- Docs: architecture, API, storage, security, benchmark, progress.
- GPU performance numbers: measured (see `docs/benchmark.md`): text p50 24 ms,
  1080p+OCR p50 88 ms, 8-way text 89.9 req/s; retrieval R@5 = 1.0 on the synthetic
  fixture set.
- Not done: ANN index evaluation on real embeddings (random-vector recall is poor,
  see benchmark), CPU/memory tuning against a real 24 h capture.

## Ordering constraints respected

- Capture/OCR never depend on the embedding server.
- The daemon starts capture and the embedding worker independently; the UI is a
  separate process using IPC.
- Storage schema and the IPC/facade contracts were implemented before the UI.
