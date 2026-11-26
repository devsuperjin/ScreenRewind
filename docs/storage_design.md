# Storage Design

All state is local, under the XDG base directories:

```text
$XDG_DATA_HOME/recall/                 (default ~/.local/share/recall, mode 0700)
├── metadata.db                        SQLite (WAL)
├── vectors/                           embedded LanceDB
├── screenshots/YYYY/MM/DD/<id>.webp
└── thumbnails/YYYY/MM/DD/<id>.webp
$XDG_CONFIG_HOME/recall/config.yaml    (0600)
$XDG_STATE_HOME/recall/logs/recall.log
$XDG_RUNTIME_DIR/recall/recall.sock    (0600, per-user IPC)
```

## SQLite (metadata)

`metadata.db` uses WAL, `synchronous=NORMAL`, `foreign_keys=ON`, transactions and
parameterized SQL. Migrations are versioned SQL files in
`client/recall/storage/migrations/` and applied transactionally.

Tables:

- `snapshots` — one row per captured frame:
  `id, timestamp_ms (UTC ms), screen_id, application, window_title, image_path,
  thumbnail_path, image_hash, perceptual_hash, ocr_text, ocr_blocks (JSON),
  ocr_status, ocr_error, ocr_duration_ms, ocr_model_version, embedding_status,
  embedding_error, embedding_fingerprint, canonical_snapshot_id, width, height,
  image_bytes, deleted, created_at_ms`.
  Ordinary indexes on time, application and pipeline status; **no FTS/BM25 table**.
- `embedding_tasks` — durable queue with `state`, `priority`, `attempts`,
  `max_attempts`, `next_attempt_ms`, `lease_until_ms`, `worker_id`, error fields
  and a unique `(snapshot_id, fingerprint)` key for idempotent enqueueing.
- `settings` — key/value session state (consent, last capture time).
- `schema_migrations` — applied migration versions.

Deleting a snapshot is a soft delete (`deleted=1`, OCR text cleared) plus removal
of its image files, tasks and vectors. `storage cleanup` also deletes orphans
(files without metadata rows) and applies retention/quota.

## LanceDB (vectors)

One table per embedding fingerprint: `vectors_<fingerprint-digest>`.

```python
schema = pa.schema([
    pa.field("snapshot_id", pa.string()),
    pa.field("timestamp_ms", pa.int64()),
    pa.field("application", pa.string()),
    pa.field("screen_id", pa.string()),
    pa.field("embedding_fingerprint", pa.string()),
    pa.field("vector", pa.list_(pa.float32(), dimension)),
])
```

- Cosine distance; the client L2-normalizes vectors, and `similarity = 1 - distance`.
  Distance is never shown as similarity in CLI/UI.
- Writes use `merge_insert("snapshot_id")` (idempotent upsert).
- Search applies metadata filters (`timestamp_ms`, `application`, `screen_id`) as a
  prefilter before top-k.
- MVP uses exact (flat) search. `create_ann_index()` (IVF_PQ) exists but is only
  invoked when benchmarks justify it; `index_type: flat` is the default.
- Table objects are refreshed (`checkout_latest`) before reads so multiple
  processes (daemon, CLI, UI) never serve stale rows after a delete.
- Model change => new fingerprint table. `recall index rebuild` drops the current
  table, marks all snapshots pending and re-enqueues them. Old tables can be
  removed with `index rebuild` (current fingerprint) or by deleting `vectors/`.

## Consistency

SQLite and LanceDB share no transaction, so:

1. snapshot metadata is written before its embedding task is enqueued;
2. a task only completes after the vector upsert succeeds;
3. retries are idempotent by `snapshot_id`;
4. a worker re-reads metadata before writing, so deleted snapshots are skipped;
5. `storage cleanup` and `index stats` detect and repair drift;
6. `recall index rebuild` is the recovery path for partial writes.

## Retention, quota, permissions

- `storage.retention_days` (default 30) purges older snapshots on
  `recall storage cleanup` (and can be scheduled by the user).
- `storage.quota_gb` evicts the oldest snapshots until the screenshot store is
  below quota.
- Data/config dirs are created with `0700`/`0600`; the IPC socket is `0600` and
  rejects connections from other UIDs (`SO_PEERCRED`).
- Images are stored as WebP (quality 85) with a 320 px thumbnail. The model input
  is a separate, downscaled JPEG (max pixels configurable) so 4K screenshots are
  not uploaded verbatim.
