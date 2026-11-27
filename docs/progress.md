# Progress & Verification Status

Last updated: 2026-11-26 (Asia/Shanghai). Everything below was executed on the
development host; nothing is estimated or invented.

## What works end-to-end (verified)

| Capability | Evidence |
| --- | --- |
| **Real Wayland screen capture (portal + PipeWire)** | **live**: 3840×2160 frames, 7/7 snapshots OCR'd and indexed, `backend=wayland` |
| Capture (mock backend) → dedup → WebP + SQLite | daemon runs with real embedding server: 20 snapshots created, 19 indexed |
| Real local OCR (RapidOCR, ONNX CPU) | `tests/e2e/test_real_ocr.py` reads rendered "jenkins…GPU…error" text and matches a query |
| Persistent embedding queue + leases/backoff | unit + integration tests; daemon kept 300+ tasks `PENDING` while the server was offline |
| OpenAI-compatible client (text + image/OCR joint) | real vLLM server: text/image/joint all 2048-d, normalized |
| LanceDB upsert / cosine search / prefilter / delete | vector-store unit tests + retrieval integration tests |
| Natural language search via CLI | against the real 2B model: `0.2357 … MockTerminal` for "GPU initialization error jenkins" |
| Offline recovery | integration test: task stays pending, then indexes after the server returns |
| Deletion consistency | snapshot + files + tasks + vectors removed; workers skip deleted snapshots |
| IPC daemon, pause/resume/capture-now | live CLI smoke run |
| Consent gating, exclusions, sensitive skip/redact, retention/quota | unit/integration tests |
| Desktop UI | offscreen smoke test + manual offscreen flows; prominent **Stop/Start recording** control (persisted across restarts) |

## Test results

```text
# with the real embedding server running:
RECALL_TEST_EMBEDDING_URL=http://127.0.0.1:8000/v1 uv run pytest -q
108 passed, 1 skipped in 11.5s

# without a server (normal CI):
uv run pytest -q
105 passed, 3 skipped        # the 2 GPU tests report NOT RUN

# tiers
uv run pytest -q -m unit          81 passed
uv run pytest -q -m integration   20 passed
uv run pytest -q -m e2e            3 passed
uv run pytest -q -m gpu_required   2 passed   # real model, real GPU
```

The Wayland portal capture test is skipped in automated runs because it needs an
interactive consent dialog, but the flow was verified manually: the portal dialog
was approved, PipeWire frames arrived (3840×2160, luma 0–255, real desktop content),
and the live daemon is capturing and indexing with `backend=wayland`. Per design,
`application`/`window_title` are `null` on Wayland (no global active-window API).

Two backend defects were found and fixed during this verification:
1. the D-Bus connection (and therefore the portal session) was closed before
   capture started, tearing down the PipeWire node;
2. the PipeWire remote fd was not passed to `pipewiresrc`, and appsink negotiated
   BGRx (4 bytes/px), so frames were missing/mis-sized. The session now stays
   alive on a dedicated loop thread, `OpenPipeWireRemote` is called on the same
   connection (dbus-next returns the fd), appsink caps are forced to RGB, and a
   format normalizer handles any remaining 4-byte layout.

The X11 desktop test **ran and passed** (captures frames + EWMH metadata). Under
this GNOME Wayland session the frames are black because XWayland cannot see native
Wayland windows; that is a session limitation and the portal backend is the correct
path here.

## Real server deployment on this host

| Item | Value |
| --- | --- |
| Runtime | Docker container `recall-embedding` (restart: unless-stopped) |
| Image | `vllm-triton-base:20261019` (vLLM 0.32.1rc1.dev, torch 2.12+rocm10.0, gfx1151 in `PYTORCH_ROCM_ARCH`) |
| Model | `Qwen/Qwen3-VL-Embedding-2B`, 4.26 GB, downloaded via ModelScope |
| Weights | `/mnt/ai_toolpartition/recall-embedding/models/qwen3-vl-embedding-2b` |
| Cache/logs | `/mnt/ai_toolpartition/recall-embedding/{hf,logs}` |
| Endpoint | `http://127.0.0.1:8000/v1` (loopback only) |
| Dimension | **2048**, model output already L2-normalized (norm = 1.0000) |
| Pooling | vLLM pooling runner, `seq_pooling_type=LAST`, bfloat16, max-model-len 8192 |
| Startup | ~2–3 min (model load 4.27 GiB, engine init); health OK |
| Reproduce | `/mnt/ai_toolpartition/recall-embedding/run.sh 2b` or `docker compose -f server/compose.local.yaml up -d` |

Real smoke test (`server/smoke_test.py`):

```text
[PASS] health, models
[PASS] text-embedding:        dimension=2048 norm=1.0000
[PASS] image-embedding:       dimension=2048 norm=1.0000
[PASS] image+ocr-embedding:   dimension=2048 norm=1.0000
[PASS] dimension-consistency: text=2048, joint=2048
[PASS] cross-modal-retrieval: match=0.3763 > other=-0.0254
```

An 8B variant (already present on the host) was also validated end-to-end before
switching to the 2B default: 4096-d, smoke PASS. The repo keeps 2B as the default
candidate.

## Benchmarks actually measured

### Embedding latency (real 2B server, single request stream unless noted)

| Workload | n | p50 (ms) | p95 (ms) | p99 (ms) | req/s |
| --- | --- | --- | --- | --- | --- |
| text (conc 1) | 10 | 24.0 | 26.1 | 27.1 | 40.9 |
| image 1280×720 + 200 char OCR | 5 | 44.5 | 47.5 | 48.2 | 21.8 |
| image 1920×1080 + 2000 char OCR | 5 | 87.8 | 119.3 | 125.4 | 10.6 |
| image 2560×1440 + 2000 char OCR | 5 | 112.0 | 149.7 | 156.9 | 8.2 |
| text concurrency 2 / 4 / 8 | 10 each | 43.2 / 60.9 / 70.0 | 47.7 / 73.4 / 103.3 | 50.3 / 74.7 / 105.1 | 44.5 / 63.4 / 89.9 |

Cold start 29.3 ms, warm text 24.0 ms; mean request body ~120 KB; error rate 0 %.
GPU monitoring via `amd-smi` on this APU reports VRAM 1736/2048 MB and no
utilization/power values — recorded as unavailable, not fabricated.

### Semantic retrieval accuracy (real 2B server, 8 synthetic screens, 10 queries)

| Pass | R@1 | R@5 | R@10 | MRR |
| --- | --- | --- | --- | --- |
| image only | 0.800 | 1.000 | 1.000 | 0.883 |
| image + OCR | 0.800 | 1.000 | 1.000 | 0.883 |

OCR fusion delta: 0.000 on this synthetic set (the rendered text is visible to the
vision encoder, so OCR adds no ranking signal here). This is a measured result, not
a claim that OCR never helps; real screenshots with tiny/dense text may differ.

### LanceDB (dim=768 random normalized vectors, 50 queries, top-10)

| Vectors | Upsert rows/s | Exact p50 (ms) | ANN p50 (ms) | ANN Recall@10 | Table size |
| --- | --- | --- | --- | --- | --- |
| 10,000 | 15,823 | 6.3 | 2.6 | 0.072 | 32 MB |
| 100,000 | 46,560 | 52.6 | 3.5 | 0.028 | 302 MB |
| 1,000,000 | 56,034 | 334.3 | 3.9 | 0.012 | 3,010 MB |

ANN is fast but has unacceptable recall on random vectors → the MVP keeps exact
search. Details in `docs/benchmark.md`; raw JSON in `benchmarks/results/`.

### System resources (mock-capture load test, real OCR, embedding offline)

OCR p50 418.9 ms / p95 431.9 ms; capture p50 3.8 ms; RSS ~294 MB; ≈21 % of 32
cores; embedding queue depth mean 3; 0 failed tasks; ~4.8 KB/s screenshot growth
at the synthetic rate.

## ROCm / GPU verification

- `server/check_rocm.sh`: **PASS** — gfx1151, ROCm 7.2.1, `/dev/kfd` +
  `/dev/dri/renderD128`, user in `video`/`render`.
- Real vLLM ROCm inference: **PASS** (2B, 2048-d, text/image/joint + cross-modal).
- Real GPU pytest tier: **2 passed** with `RECALL_TEST_EMBEDDING_URL` set.
- 8B alternative: **PASS** during validation (4096-d); not the running default.

## Post-suspend recovery and recording control (2026-11-27)

The stack stopped producing snapshots after the machine slept overnight. Two
independent failures were found:

1. **Dead keep-alive socket** — the daemon's long-lived HTTP connection to vLLM
   was invalid after resume (`ReadError`), so queries failed even though the
   server was healthy. `EmbeddingClient` now retries once with a fresh connection
   on transport errors.
2. **Dead Wayland stream** — the portal/PipeWire session does not survive suspend;
   capture returned no frames and dedup kept the last one. The capture service now
   detects a wall-clock/monotonic gap > 30 s, rebuilds the portal session (restore
   token persisted via `persist_mode=2`), resets dedup and increments a
   `recoveries` counter. Repeated empty captures also trigger a rate-limited
   rebuild.

The UI gained a prominent **Screen recording** bar (top right):

- `Stop recording` / `Start recording` toggles capture through the daemon;
- states for `Starting service`, `Grant consent`, `Capture disabled`,
  `Waiting for screen-share permission`, `Backend unavailable`;
- the pause choice is stored in SQLite (`capture_paused`) and honoured by the
  daemon after a restart, so recording never resumes silently;
- the window raises itself when launched from the CLI.

Verified live: portal restored, new snapshots indexed, pause persisted across a
daemon restart, and the record bar rendered "Stop recording" in a captured frame.

### "Start does not record" follow-up

Resuming *did* call the daemon and clear the pause flag, but the first resumed frame
was identical to the previous one, so change detection skipped it and the timeline
(which loaded only once) showed nothing new — the UI looked dead. Fixed with:

- a forced keyframe on resume (`ChangeDetector.force_keep_next`), so a new snapshot
  is written within one interval even if the screen has not changed;
- the timeline refreshes every 10 s while visible;
- the record bar shows `last HH:MM:SS` so activity is visible at a glance;
- optimistic UI state on toggle, removing the window where a quick second click
  still acted on the stale paused value.

Verified: 118 → 123 snapshots across a pause/resume cycle with a static screen.

## Silent PipeWire freeze and stale UI config (2026-11-27, later)

Two more issues found while validating the 8B switch:

1. **Capture appeared alive but was frozen.** GNOME stopped delivering frames;
   the backend kept returning the cached last frame, so change detection saw an
   unchanged screen forever while the status bar still said "recording". The
   capture service now watches the age of the newest PipeWire sample: on resume a
   frame older than 20 s, or while running older than 120 s, triggers a rebuild of
   the portal session (restore token makes it prompt-free) and resets dedup.
2. **The GUI showed the old model.** The window process predated the config
   change and loads `config.yaml` at startup. The UI was restarted; the status
   bar tooltip now shows the running model and base URL, and Settings reflects
   `Qwen/Qwen3-VL-Embedding-8B`.

Verified after the fixes: fresh snapshots every few seconds (166 total), 8B
4096-dimensional index with 165/166 indexed, no pending tasks.

## Known gaps / next steps

1. Validate restore-token reuse across daemon restarts (the token is persisted and
   used, but a clean re-consent dialog may still appear on some GNOME versions).
2. Evaluate ANN on real embeddings before enabling IVF_PQ (current data argues
   against it at these scales).
3. Long-running resource profiling (24 h capture) and storage-growth tuning.
4. Optional: schedule `recall storage cleanup` via a systemd timer.
