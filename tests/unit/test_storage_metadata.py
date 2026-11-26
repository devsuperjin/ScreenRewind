from __future__ import annotations

import json

import pytest

from recall.models.snapshot import OCRBlock, Snapshot
from recall.storage.db import Database
from recall.storage.metadata_store import MetadataStore
from recall.storage.task_store import (
    DONE,
    FAILED,
    PENDING,
    RETRYABLE,
    RUNNING,
    FATAL,
    TaskStore,
)


@pytest.fixture
def stores(tmp_path):
    db = Database(tmp_path / "metadata.db")
    yield MetadataStore(db), TaskStore(db), db
    db.close()


def snapshot(sid="s1", ts=1000, app="Terminal") -> Snapshot:
    return Snapshot(
        id=sid, timestamp_ms=ts, screen_id="m0", image_path=f"screenshots/{sid}.webp",
        thumbnail_path=f"thumbnails/{sid}.webp", image_hash="abc", perceptual_hash="ff",
        application=app,
    )


def test_snapshot_roundtrip(stores):
    metadata, _, _ = stores
    metadata.insert(snapshot())
    loaded = metadata.get("s1")
    assert loaded.id == "s1"
    assert loaded.application == "Terminal"
    assert loaded.ocr_status == "PENDING"
    assert loaded.status == "OCR_PENDING"


def test_update_ocr_and_embedding(stores):
    metadata, _, _ = stores
    metadata.insert(snapshot())
    blocks = [OCRBlock("error 500", 0.9, [(0, 0), (1, 0), (1, 1), (0, 1)])]
    metadata.update_ocr("s1", blocks, "error 500", "DONE", duration_ms=5.0,
                        model_version="test")
    loaded = metadata.get("s1")
    assert loaded.ocr_text == "error 500"
    assert loaded.ocr_blocks[0].text == "error 500"
    assert loaded.status == "EMBEDDING_PENDING"
    metadata.mark_indexed("s1", "fingerprint")
    assert metadata.get("s1").embedding_status == "DONE"
    assert metadata.get("s1").status == "INDEXED"


def test_timeline_filters_and_order(stores):
    metadata, _, _ = stores
    metadata.insert(snapshot("a", 1000, "Terminal"))
    metadata.insert(snapshot("b", 2000, "Firefox"))
    metadata.insert(snapshot("c", 3000, "Terminal"))
    results = metadata.list_timeline(0, 10_000)
    assert [s.id for s in results] == ["c", "b", "a"]
    only_term = metadata.list_timeline(0, 10_000, application="Terminal")
    assert [s.id for s in only_term] == ["c", "a"]
    assert metadata.list_applications() == ["Firefox", "Terminal"]


def test_delete_is_soft_and_hides_rows(stores):
    metadata, tasks, _ = stores
    metadata.insert(snapshot())
    metadata.mark_indexed("s1", "fp")
    tasks.enqueue("s1", "fp")
    deleted = metadata.delete("s1")
    assert deleted is not None
    assert metadata.get("s1") is None
    assert metadata.get("s1", include_deleted=True).deleted is True
    assert metadata.get("s1", include_deleted=True).ocr_text == ""
    assert tasks.counts().get(PENDING, 0) == 0


def test_delete_range_and_purge(stores):
    metadata, _, _ = stores
    for i in range(5):
        metadata.insert(snapshot(f"s{i}", i * 1000))
    assert len(metadata.delete_range(1000, 3000)) == 2
    assert len(metadata.purge_before(4000)) == 2
    assert metadata.stats().snapshots == 1


def test_settings_kv(stores):
    metadata, _, _ = stores
    assert metadata.get_setting("consent_granted") is None
    metadata.set_setting("consent_granted", "1")
    assert metadata.get_setting("consent_granted") == "1"


def test_task_claim_and_complete(stores):
    _, tasks, _ = stores
    tasks.enqueue("s1", "fp", max_attempts=3)
    claimed = tasks.claim("w1")
    assert len(claimed) == 1
    assert claimed[0].state == RUNNING
    assert claimed[0].attempts == 1
    # Leased task cannot be claimed twice.
    assert tasks.claim("w2") == []
    tasks.complete(claimed[0].id)
    assert tasks.count(DONE) == 1


def test_task_enqueue_is_idempotent(stores):
    _, tasks, _ = stores
    first = tasks.enqueue("s1", "fp")
    second = tasks.enqueue("s1", "fp")
    assert first == second
    assert tasks.count(PENDING) == 1


def test_retry_backoff_then_failure(stores):
    _, tasks, _ = stores
    tasks.enqueue("s1", "fp", max_attempts=2)
    task = tasks.claim("w")[0]
    state = tasks.fail(task.id, error="503", error_class=RETRYABLE, base_delay_ms=1000)
    assert state == PENDING
    # Not ready until backoff elapses.
    assert tasks.claim("w") == []
    import time

    time.sleep(0.05)
    assert tasks.claim("w") == []
    # Force readiness.
    tasks.db.execute("UPDATE embedding_tasks SET next_attempt_ms=0 WHERE id=?", (task.id,))
    task2 = tasks.claim("w")[0]
    assert tasks.fail(task2.id, error="503", error_class=RETRYABLE) == FAILED
    assert tasks.count(FAILED) == 1


def test_fatal_error_is_not_retried(stores):
    _, tasks, _ = stores
    tasks.enqueue("s1", "fp")
    task = tasks.claim("w")[0]
    assert tasks.fail(task.id, error="401", error_class=FATAL) == FAILED
    assert tasks.claim("w") == []


def test_expired_lease_requeued(stores):
    _, tasks, _ = stores
    tasks.enqueue("s1", "fp", max_attempts=3)
    tasks.claim("w", lease_seconds=0.0)
    assert tasks.count(RUNNING) == 1
    assert tasks.requeue_expired() == 1
    assert tasks.claim("w2")


def test_retry_failed_resets_attempts(stores):
    _, tasks, _ = stores
    tasks.enqueue("s1", "fp")
    task = tasks.claim("w")[0]
    tasks.fail(task.id, error="401", error_class=FATAL)
    assert tasks.retry_failed() == 1
    assert tasks.count(PENDING) == 1


def test_pending_snapshot_queries(stores):
    metadata, _, _ = stores
    metadata.insert(snapshot())
    assert len(metadata.list_pending_embedding()) == 1
    assert len(metadata.list_ocr_pending()) == 1
    metadata.set_ocr_status("s1", "FAILED", "boom")
    assert len(metadata.list_ocr_pending()) == 0
