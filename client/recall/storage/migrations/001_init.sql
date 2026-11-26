-- Initial schema for Recall. Metadata only: no full-text search structures.
CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    timestamp_ms INTEGER NOT NULL,
    screen_id TEXT NOT NULL,
    application TEXT,
    window_title TEXT,
    image_path TEXT NOT NULL,
    thumbnail_path TEXT,
    image_hash TEXT NOT NULL,
    perceptual_hash TEXT,
    ocr_text TEXT NOT NULL DEFAULT '',
    ocr_blocks TEXT NOT NULL DEFAULT '[]',
    ocr_status TEXT NOT NULL DEFAULT 'PENDING',
    ocr_error TEXT,
    ocr_model_version TEXT,
    ocr_duration_ms REAL,
    embedding_status TEXT NOT NULL DEFAULT 'PENDING',
    embedding_error TEXT,
    embedding_fingerprint TEXT,
    canonical_snapshot_id TEXT,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    image_bytes INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0,
    created_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_snapshots_timestamp ON snapshots(timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_snapshots_app ON snapshots(application);
CREATE INDEX IF NOT EXISTS idx_snapshots_ocr_status ON snapshots(ocr_status);
CREATE INDEX IF NOT EXISTS idx_snapshots_embedding_status ON snapshots(embedding_status);
CREATE INDEX IF NOT EXISTS idx_snapshots_live_time ON snapshots(deleted, timestamp_ms);

CREATE TABLE IF NOT EXISTS embedding_tasks (
    id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'PENDING',
    priority INTEGER NOT NULL DEFAULT 100,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    next_attempt_ms INTEGER NOT NULL DEFAULT 0,
    lease_until_ms INTEGER,
    worker_id TEXT,
    last_error TEXT,
    error_class TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    UNIQUE(snapshot_id, fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_tasks_ready
    ON embedding_tasks(state, next_attempt_ms);
CREATE INDEX IF NOT EXISTS idx_tasks_snapshot ON embedding_tasks(snapshot_id);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
