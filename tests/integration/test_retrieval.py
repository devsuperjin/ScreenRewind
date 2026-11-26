from __future__ import annotations

import pytest

from recall.config import AppConfig
from recall.embedding.client import EmbeddingClient
from recall.models.search import SearchFilters
from recall.retrieval.engine import RetrievalEngine
from recall.storage.db import Database
from recall.storage.metadata_store import MetadataStore
from recall.storage.vector_store import VectorStore
from recall.models.snapshot import Snapshot
from tests.conftest import MockEmbeddingServer, vector_for_text

DIM = 64


@pytest.fixture
def engine_env(tmp_path, config):
    server = MockEmbeddingServer()
    client = EmbeddingClient(config.embedding, transport=server.transport())
    db = Database(tmp_path / "meta.db")
    metadata = MetadataStore(db)
    stores: dict[str, VectorStore] = {}

    def factory(fingerprint, dimension):
        key = fingerprint.digest
        if key not in stores:
            stores[key] = VectorStore(tmp_path / "vectors", dimension,
                                      fingerprint=fingerprint.digest)
        return stores[key]

    engine = RetrievalEngine(client, metadata, factory, config)
    yield engine, client, metadata, db, stores
    db.close()


def add_snapshot(metadata, sid, ts, app, ocr_text):
    metadata.insert(Snapshot(
        id=sid, timestamp_ms=ts, screen_id="m0", application=app,
        image_path=f"screenshots/{sid}.webp", image_hash="h", perceptual_hash="p",
        ocr_text=ocr_text,
    ))


async def test_search_returns_ranked_results(engine_env):
    engine, client, metadata, db, stores = engine_env
    add_snapshot(metadata, "jenkins", 1000, "Terminal",
                 "ERROR: GPU initialization error code 0x1F jenkins")
    add_snapshot(metadata, "browser", 2000, "Firefox",
                 "python documentation tutorial")
    add_snapshot(metadata, "editor", 3000, "Code", "def hello world print function")
    dimension = await client.probe_dimension()
    store = engine.vector_store_factory(client.fingerprint(), dimension)
    store.upsert([
        {"snapshot_id": "jenkins", "timestamp_ms": 1000, "application": "Terminal",
         "screen_id": "m0", "vector": vector_for_text(
             "ERROR: GPU initialization error code 0x1F jenkins")},
        {"snapshot_id": "browser", "timestamp_ms": 2000, "application": "Firefox",
         "screen_id": "m0", "vector": vector_for_text("python documentation tutorial")},
        {"snapshot_id": "editor", "timestamp_ms": 3000, "application": "Code",
         "screen_id": "m0", "vector": vector_for_text("def hello world print function")},
    ])
    results = await engine.search("GPU initialization error in jenkins")
    assert results[0].snapshot_id == "jenkins"
    assert results[0].similarity > results[-1].similarity
    assert results[0].image_path == "screenshots/jenkins.webp"


async def test_search_applies_filters(engine_env):
    engine, client, metadata, db, stores = engine_env
    add_snapshot(metadata, "a", 1000, "Terminal", "gpu error jenkins")
    add_snapshot(metadata, "b", 9000, "Terminal", "gpu error jenkins")
    dimension = await client.probe_dimension()
    engine.vector_store_factory(client.fingerprint(), dimension).upsert([
        {"snapshot_id": "a", "timestamp_ms": 1000, "application": "Terminal",
         "screen_id": "m0", "vector": vector_for_text("gpu error jenkins")},
        {"snapshot_id": "b", "timestamp_ms": 9000, "application": "Terminal",
         "screen_id": "m0", "vector": vector_for_text("gpu error jenkins")},
    ])
    results = await engine.search("gpu error", filters=SearchFilters(start_timestamp_ms=5000))
    assert [r.snapshot_id for r in results] == ["b"]


async def test_empty_query_and_empty_index(engine_env):
    engine, _, _, _, _ = engine_env
    assert await engine.search("   ") == []
    assert await engine.search("anything") == []


async def test_deleted_snapshot_excluded_from_results(engine_env):
    engine, client, metadata, db, stores = engine_env
    add_snapshot(metadata, "a", 1000, "Terminal", "gpu error jenkins")
    dimension = await client.probe_dimension()
    engine.vector_store_factory(client.fingerprint(), dimension).upsert([
        {"snapshot_id": "a", "timestamp_ms": 1000, "application": "Terminal",
         "screen_id": "m0", "vector": vector_for_text("gpu error jenkins")},
    ])
    metadata.delete("a")
    results = await engine.search("gpu error jenkins")
    assert results == []
