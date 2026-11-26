from __future__ import annotations

import random

import pytest

from recall.models.search import SearchFilters
from recall.storage.vector_store import VectorStore

DIM = 16


def unit_vector(seed: int) -> list[float]:
    rng = random.Random(seed)
    values = [rng.uniform(-1, 1) for _ in range(DIM)]
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def make_store(tmp_path, fingerprint="fp1", dim=DIM) -> VectorStore:
    return VectorStore(tmp_path / "vectors", dim, fingerprint=fingerprint)


def test_upsert_search_and_idempotency(tmp_path):
    store = make_store(tmp_path)
    base = unit_vector(1)
    records = [
        {"snapshot_id": "a", "timestamp_ms": 1000, "application": "Terminal",
         "screen_id": "m0", "vector": base, "embedding_fingerprint": "fp1"},
        {"snapshot_id": "b", "timestamp_ms": 2000, "application": "Firefox",
         "screen_id": "m0", "vector": unit_vector(2), "embedding_fingerprint": "fp1"},
    ]
    assert store.upsert(records) == 2
    assert store.count() == 2
    hits = store.search(base, top_k=2)
    assert hits[0].snapshot_id == "a"
    assert hits[0].distance == pytest.approx(0.0, abs=1e-5)
    assert hits[0].similarity == pytest.approx(1.0, abs=1e-5)
    # Same snapshot upsert must not duplicate.
    store.upsert([{**records[0], "vector": unit_vector(3)}])
    assert store.count() == 2
    hits = store.search(unit_vector(3), top_k=1)
    assert hits[0].snapshot_id == "a"


def test_filters_are_applied_before_topk(tmp_path):
    store = make_store(tmp_path)
    target = unit_vector(10)
    store.upsert([
        {"snapshot_id": "old", "timestamp_ms": 1000, "application": "Terminal",
         "screen_id": "m0", "vector": unit_vector(10)},
        {"snapshot_id": "new", "timestamp_ms": 5000, "application": "Terminal",
         "screen_id": "m1", "vector": unit_vector(11)},
        {"snapshot_id": "other-app", "timestamp_ms": 5000, "application": "Firefox",
         "screen_id": "m0", "vector": unit_vector(10)},
    ])
    hits = store.search(target, top_k=10, filters=SearchFilters(
        start_timestamp_ms=4000, end_timestamp_ms=6000, application="Terminal"))
    assert [h.snapshot_id for h in hits] == ["new"]
    hits = store.search(target, top_k=10, filters=SearchFilters(screen_id="m0"))
    assert {h.snapshot_id for h in hits} == {"old", "other-app"}


def test_delete_and_stats(tmp_path):
    store = make_store(tmp_path)
    store.upsert([
        {"snapshot_id": "a", "timestamp_ms": 1, "application": "T", "screen_id": "m0",
         "vector": unit_vector(1)},
        {"snapshot_id": "b", "timestamp_ms": 2, "application": "T", "screen_id": "m0",
         "vector": unit_vector(2)},
    ])
    assert store.delete(["a"]) == 1
    assert store.count() == 1
    assert store.delete(["missing"]) == 1
    stats = store.stats()
    assert stats.rows == 1
    assert stats.has_ann_index is False
    assert "fp1" in stats.index_name


def test_fingerprint_tables_are_isolated(tmp_path):
    store_a = make_store(tmp_path, "fp1")
    store_b = make_store(tmp_path, "fp2")
    store_a.upsert([{"snapshot_id": "a", "timestamp_ms": 1, "application": "T",
                     "screen_id": "m0", "vector": unit_vector(1)}])
    store_b.upsert([{"snapshot_id": "b", "timestamp_ms": 2, "application": "T",
                     "screen_id": "m0", "vector": unit_vector(2)}])
    assert store_a.count() == 1
    assert store_b.count() == 1
    assert store_a.table_name != store_b.table_name


def test_dimension_mismatch_rejected(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.upsert([{"snapshot_id": "x", "timestamp_ms": 1, "application": "T",
                       "screen_id": "m0", "vector": [1.0, 0.0]}])


def test_missing_table_search_returns_empty(tmp_path):
    store = make_store(tmp_path, "absent")
    assert store.search(unit_vector(1), top_k=5) == []
    assert store.exists() is False
