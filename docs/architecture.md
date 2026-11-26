# Architecture

Recall is a local-first desktop semantic memory for Linux. Screenshots never
leave the machine; only a downscaled JPEG plus OCR text is sent to a single
multimodal embedding model.

```text
Capture backend (X11 / Wayland portal / mock)
   -> change detection (exact hash -> pHash -> OCR-aware)
   -> privacy filter (exclusions -> sensitive scan -> skip/redact)
   -> WebP original + thumbnail (local)
   -> SQLite snapshot row + persistent embedding task
   -> OCR worker (RapidOCR, ONNX CPU, loaded once)
   -> EmbeddingWorker (asyncio, bounded concurrency, leases)
   -> EmbeddingClient -> POST /v1/embeddings -> joint vector (FP32, L2)
   -> LanceDB table per embedding fingerprint
   -> RetrievalEngine (query embedding + cosine top-k with metadata prefilter)
   -> PySide6 UI / CLI / IPC
```

## Process model

| Component | Process | Notes |
| --- | --- | --- |
| Capture + OCR + embedding queue | `recall service _daemon` | long-lived, independent of the UI |
| IPC | Unix socket in `$XDG_RUNTIME_DIR/recall` | `0700` dir, `0600` socket, `SO_PEERCRED` UID check |
| UI | `recall ui` (PySide6) | talks to the daemon via IPC; read-only local fallback |
| CLI | `recall ...` | same facade (`recall.service.facade.Recall`) as UI and daemon |

Closing the UI does not stop capture. `recall service stop` does.

## Data flow decisions

1. **One joint vector per snapshot.** Image and OCR text are sent together in a
   single `messages` request; there is no separate text index.
2. **Only vector search.** No FTS5, BM25, RRF, reranker or LLM rewrite anywhere in
   the codebase; OCR text is stored for display and change detection only.
3. **Fingerprint isolation.** `EmbeddingFingerprint` (model, revision, dimension,
   normalization, query/document/preprocessing template versions) hashes to a
   table name. Vectors from a different fingerprint never share a table, even at
   the same dimension.
4. **Persistent queue.** Tasks live in SQLite with leases and exponential backoff;
   a crashed worker's lease expires and the task is retried. Fatal errors (401,
   dimension mismatch, rejected payload) are not retried blindly.
5. **Deletion consistency.** Deleting a snapshot removes metadata, image files,
   pending tasks and vectors (all fingerprint tables when the server is offline).
   Workers re-check metadata before writing, so a deleted snapshot cannot be
   re-indexed.

## Capture backends

- **X11**: `mss` per monitor, EWMH `_NET_ACTIVE_WINDOW` for application/title.
- **Wayland**: XDG Desktop Portal `ScreenCast` (monitor/window selection owned by
  the user) + PipeWire via GStreamer. A restore token is cached so the user is not
  re-prompted every interval. Active-window metadata is unavailable by design and
  is reported as `null` rather than guessed.
- **Mock**: deterministic synthetic screens for CI and headless demos.

Backend selection is auto-detected from `XDG_SESSION_TYPE`, `WAYLAND_DISPLAY`,
`DISPLAY`; failures are surfaced, never silently replaced by the mock backend.

## Scheduling and backpressure

The capture loop is a monotonic-clock scheduler (no drift accumulation, missed
slots are skipped). Frames go through a bounded queue that drops the *oldest*
frame when saturated and records counters. Capture, OCR and embedding never block
each other or the Qt main thread.

## Deduplication

1. exact pixel hash -> skip identical frames;
2. pHash Hamming distance (default 4) -> candidates;
3. for candidates, OCR text comparison: new numbers/error codes/commands/text keep
   the frame. OCR failures keep the screenshot.
4. periodic keyframe every 60 s is always kept.

Semantic deduplication after embedding is implemented but **off by default**
(`deduplication.semantic_enabled`); it requires high vector similarity *and* visual
similarity *and* no important OCR change within a 60 s window, and records the
canonical snapshot id when a duplicate is skipped.

## Failure behaviour

- Embedding server offline: capture and OCR continue; tasks stay `PENDING` with
  backoff; the UI shows "embedding offline" and disables semantic search.
- OCR failure: screenshot is stored with `OCR_FAILED`, retryable.
- Vector/metadata inconsistency: `recall index stats`, `recall index rebuild`,
  `recall storage cleanup` repair and re-index.

## Deliberate non-goals

Windows/macOS capture (backend interface is ready), multi-user/server deployment,
generative LLM features, cloud sync, cross-device history.
