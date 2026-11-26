# AGENTS.md — working in this repository

## What this is

Recall: a local-first Linux desktop semantic memory. Python 3.12, `uv`, PySide6 UI,
SQLite metadata, embedded LanceDB vectors, RapidOCR on ONNX CPU, and a single
multimodal embedding model served by vLLM ROCm through `/v1/embeddings`.

## Commands

```bash
uv sync --extra dev --extra wayland
uv run recall doctor
uv run pytest -q -m unit
uv run pytest -q -m integration
uv run pytest -q -m e2e
uv run pytest -q
uv run recall --config /tmp/test.yaml service start --backend-mock
uv run python scripts/mock_embedding_server.py --port 18000
uv run python server/smoke_test.py --base-url http://127.0.0.1:18000/v1
```

Environment note for this machine: `.venv` is a symlink to
`/mnt/ai-workspace/screenrewind/venv` because the root filesystem is nearly full.
Set `UV_CACHE_DIR=/mnt/ai-workspace/screenrewind/uv-cache` before `uv` commands.
This is a local workaround, not a project requirement.

## Architecture rules (do not break)

1. Screenshots/OCR stay local. Only a downscaled JPEG + OCR text may be sent to the
   embedding server.
2. Exactly one multimodal embedding model. No second text model, no generative LLM.
3. One joint vector per snapshot; both text queries and snapshots use the same
   `/v1/embeddings` endpoint.
4. **No full-text search**: no FTS5, BM25, keyword search, RRF, reranker or LLM
   query rewrite. OCR text is for display, dedup and privacy checks only.
5. Vectors from different `EmbeddingFingerprint`s must never share a LanceDB table.
6. Capture, OCR, embedding and UI are decoupled; never block the Qt main thread.
7. No silent fallbacks: if the backend/server/OCR is unavailable, report it.
8. Tests must not fake results; SKIP means NOT RUN.

## Layout

```text
client/recall/            application package (CLI entry point `recall`)
  config.py               typed YAML config (pydantic, extra=forbid)
  models/                 dataclasses: Snapshot, OCRBlock, ScreenFrame, search types
  capture/                backend protocol, x11/wayland/mock backends, scheduler,
                          dedup, privacy, CaptureService
  ocr/                    engine protocol, RapidOCR wrapper, OCRWorker
  embedding/              payload protocol, preprocessing, async client, queue worker
  storage/                SQLite (db, metadata, tasks), image files, LanceDB, migrations
  retrieval/engine.py     the only search path (vector + prefilter)
  service/                facade (shared business logic), IPC, daemon, lifecycle
  ui/                     PySide6 app (import lazily; never from core modules)
tests/unit|integration|e2e|desktop|gpu + conftest mock embedding server
benchmarks/               real benchmark tools; never invented numbers
server/                   vLLM ROCm launch/compose/check/smoke test
docs/                     architecture, storage, API, security, plan, progress
```

## Conventions

- Type hints, `from __future__ import annotations`, dataclasses for models,
  Pydantic only for configuration.
- Parameterized SQL only; schema changes go through `storage/migrations/*.sql`.
- Do not log payloads, OCR text, queries, screenshots or secrets.
- Keep public interfaces stable: `CaptureBackend`, `EmbeddingClient`,
  `RetrievalEngine`, `MetadataStore`, `VectorStore`, `Recall` facade.
- When a pipeline step fails, record the failure state in SQLite (and error class)
  so it is recoverable, rather than dropping data silently.
- After changing a module, run its tests and update `docs/progress.md`.

## Environment gotchas

- GNOME/Wayland: `mss`/X11 can only see the XWayland root (black frames). Use the
  Wayland portal backend; it requires an interactive consent dialog.
- The portal backend needs `dbus-next` + GStreamer PipeWire; without them it raises
  `CaptureBackendUnavailable` with an install hint. On this host PyGObject and
  python3-dbus come from the system (`/usr/lib/python3/dist-packages`) and are
  exposed to the venv via a `.pth` file — a local environment workaround, not a
  project dependency.
- The portal session must stay alive while capturing (closing its D-Bus connection
  destroys the PipeWire node); `WaylandPortalBackend` keeps it on a dedicated loop
  thread and passes the `OpenPipeWireRemote` fd to `pipewiresrc`.
- LanceDB readers must re-checkout the latest table version before reads; tables
  are cached per process (see `VectorStore._latest`).
- The daemon's IPC socket lives in `$XDG_RUNTIME_DIR/recall` and is UID-checked.
- `--config` is a global CLI flag: `recall --config PATH service start`.
