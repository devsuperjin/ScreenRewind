# Recall

Local-first **multimodal desktop semantic memory** for Linux, in the spirit of
Windows Recall: continuous background screenshots, on-device OCR, and natural
language search over your own screen history.

- Screenshots, OCR and all metadata/vectors stay **local**.
- One multimodal embedding model (image + OCR text in a single joint vector)
  behind a standard OpenAI-compatible `/v1/embeddings` endpoint.
- **Pure vector search** — no full-text index, BM25, RRF, reranker or LLM.
- Persistent queue, offline recovery, deduplication, privacy filters, retention
  and quota management, IPC daemon and a real PySide6 desktop app.

```text
X11 / Wayland portal / mock capture
  -> change detection -> privacy filter -> WebP + SQLite
  -> RapidOCR (CPU) -> joint embedding (vLLM ROCm) -> LanceDB
  -> natural language -> cosine top-k -> timeline / viewer / CLI
```

## Status at a glance

| Area | Status |
| --- | --- |
| Client pipeline (capture → OCR → embed client → LanceDB → retrieval) | **verified**, 107 automated tests pass |
| X11 backend | verified on X11 (under Wayland/XWayland frames are black — use the portal) |
| Wayland portal backend | **verified live** (interactive consent, PipeWire frames) |
| Real local OCR (RapidOCR, ONNX CPU) | verified in an end-to-end test |
| vLLM ROCm GPU inference, real model | **verified** — Qwen3-VL-Embedding-2B, 2048-d, smoke PASS on gfx1151 |
| ROCm device prerequisites | **PASS** (`/dev/kfd`, `/dev/dri`, gfx1151, ROCm 7.2.1) |
| Benchmarks | real numbers for embedding latency, retrieval accuracy and vector search |

See [`docs/progress.md`](docs/progress.md) for the exact, current evidence.

## Requirements

- Linux x86_64 (X11 or Wayland), Python 3.11–3.13, [`uv`](https://docs.astral.sh/uv/)
- AMD GPU + ROCm for the real embedding server (see [`server/README.md`](server/README.md))
- For Wayland capture: `dbus-next` (the `wayland` extra) plus PyGObject/GStreamer
  with the PipeWire plugin (`gstreamer1.0-pipewire`, `gir1.2-gstreamer-1.0`).

## Install

```bash
git clone <this-repo> recall && cd recall
uv sync --extra dev                 # add --extra wayland for the portal backend
uv run recall init                  # writes ~/.config/recall/config.yaml, data dir
uv run recall doctor                # environment/dependency/GPU/session checks
```

`recall init` does not enable capture. Capture also requires explicit consent.

## Run

```bash
# 1. embedding server (see server/README.md), or for a UI/CLI demo without a GPU:
uv run python scripts/mock_embedding_server.py --port 18000
#    then set embedding.base_url: http://127.0.0.1:18000/v1 in the config

# 2. consent + background service
uv run recall consent               # explains local storage + remote inference
uv run recall service start
uv run recall service status        # running, paused, pending tasks, backend
uv run recall capture now
uv run recall service pause|resume
uv run recall service stop

# 3. desktop app
uv run recall ui
```

Search from the CLI (uses the daemon when it is running, otherwise a local facade):

```bash
uv run recall search "Jenkins GPU initialization error" --top-k 5 --show-text
uv run recall search "architecture diagram" --application Firefox --json
```

Other commands: `recall embedding test|retry`, `recall ocr status|retry`, `recall index stats|rebuild`,
`recall storage stats|cleanup`, `recall config show|path`, `recall doctor`.

## Configuration

YAML with a typed Pydantic model; invalid files fail with a clear error, unknown
keys are rejected. Defaults live in [`configs/default.yaml`](configs/default.yaml)
and `recall init` copies them to `~/.config/recall/config.yaml` (mode 0600).
Secrets are never stored in YAML: the API key is read from the environment
variable named by `embedding.api_key_env`.

## Service and desktop integration

```bash
bash scripts/install_service.sh     # systemd --user unit + .desktop entry, no sudo
systemctl --user enable --now recall.service
```

`packaging/recall.service` and `packaging/recall.desktop` are the templates.
Uninstall: disable the unit, remove the unit/desktop files, and delete
`~/.local/share/recall`, `~/.config/recall`, `~/.local/state/recall` if desired.

## Tests

Tests are split into tiers with pytest markers; normal CI needs neither a GPU nor
a desktop:

```bash
uv run pytest -q -m unit           # fast, no external services
uv run pytest -q -m integration    # storage/queue/retrieval/IPC/worker
uv run pytest -q -m e2e            # mock screen -> real OCR -> mock server -> search
uv run pytest -q                   # everything (GPU/desktop tests skip cleanly)

# real hardware tiers (not run in CI):
RECALL_TEST_EMBEDDING_URL=http://127.0.0.1:8000/v1 uv run pytest -q -m gpu_required
RECALL_TEST_PORTAL=1 uv run pytest -q -m desktop_required
```

A skipped GPU/desktop test means **NOT RUN**, never PASS.

## Benchmarks

```bash
uv run recall benchmark vector-search --sizes 10000 100000 --output /tmp/vs.json
uv run recall benchmark embedding --concurrency 1 --requests 20
uv run recall benchmark retrieval
```

Measured on this host with the real 2B server: text p50 24 ms (41 req/s at
concurrency 1), 1080p screenshot + 2000-char OCR p50 88 ms, 8-way text 89.9 req/s;
retrieval R@1 0.80 / R@5 1.00 / MRR 0.883 on the synthetic fixture set. Benchmarks
only report measurements they actually took; without a reachable embedding server
they write `"status": "NOT_RUN"`. Random-vector results prove performance, not
semantic quality. See [`docs/benchmark.md`](docs/benchmark.md).

## Privacy & security

Consent is required before any capture; the tray/status bar always shows capture
state; pause is one click. Excluded applications, window-title regexes, sensitive
content detection (`skip` or pixel+text `redact`), screen-lock pause, retention and
quota are implemented. Pattern detection **cannot guarantee** finding every secret —
read [`docs/security.md`](docs/security.md) before using this on sensitive work.

## Documentation

- [Architecture](docs/architecture.md)
- [API contract](docs/api_contract.md)
- [Storage design](docs/storage_design.md)
- [Security & privacy](docs/security.md)
- [Implementation plan](docs/implementation_plan.md)
- [Progress / verification status](docs/progress.md)
- [Embedding server deployment](server/README.md)
- [Agent/developer guide](AGENTS.md)

## Known limitations

- The verified server uses a locally built ROCm vLLM image
  (`vllm-triton-base:20261019`, vLLM 0.32.1rc1.dev, PyTorch 2.12+rocm10.0) and
  local 2B weights downloaded via ModelScope; `server/README.md` documents the
  exact deployment. The official `vllm/vllm-openai-rocm` image path is provided
  but was not the one validated here (no direct network pull was performed).
- Wayland capture depends on the desktop portal and the user's screen selection;
  global active-window metadata is unavailable by design. The portal flow needs
  an interactive consent dialog and is marked NOT RUN in this environment.
- Under GNOME Wayland, the X11 backend can only see the XWayland root (black);
  use the portal backend there.
- Semantic deduplication is implemented but disabled by default until validated.
- OCR quality depends on resolution and language; ambiguous results are kept.
