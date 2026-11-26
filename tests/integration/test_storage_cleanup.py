from __future__ import annotations

import asyncio

import pytest

from recall.config import AppConfig
from recall.embedding.client import EmbeddingClient
from recall.service.facade import Recall
from tests.conftest import MockEmbeddingServer


def make_config(tmp_path) -> AppConfig:
    return AppConfig.model_validate({
        "capture": {"enabled": False},
        "storage": {"data_dir": str(tmp_path / "data"), "retention_days": 30, "quota_gb": 1},
    })


@pytest.fixture
def facade(tmp_path, mock_server):
    client = EmbeddingClient(make_config(tmp_path).embedding,
                             transport=mock_server.transport())
    app = Recall(make_config(tmp_path), client=client)
    yield app
    asyncio.run(app.aclose())


def snapshot(app, sid, ts, image_bytes=100):
    from recall.models.snapshot import Snapshot

    app.metadata.insert(Snapshot(
        id=sid, timestamp_ms=ts, screen_id="m0", image_path=f"screenshots/{sid}.webp",
        image_hash="h", perceptual_hash="p", application="Terminal",
    ))
    path = app.images.resolve(f"screenshots/{sid}.webp")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * image_bytes)


def test_storage_stats_and_cleanup_retention(facade):
    from recall.utils.timeutil import now_ms

    old = now_ms() - 60 * 86_400_000
    snapshot(facade, "old", old)
    snapshot(facade, "new", now_ms())
    stats = facade.storage_stats()
    assert stats["snapshots"] == 1 + 1
    result = facade.cleanup()
    assert result["removed_snapshots"] == 1
    assert facade.metadata.get("old") is None
    assert facade.metadata.get("new") is not None


def test_cleanup_removes_orphans(facade):
    orphan = facade.data_path / "screenshots" / "2020/01/01/orphan.webp"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"orphan")
    result = facade.cleanup()
    assert result["orphan_files"] >= 1
    assert not orphan.exists()


def test_cleanup_enforces_quota(facade):
    from recall.utils.timeutil import now_ms

    # 1 GB quota; write a fake 1.1 GB image to force eviction of the oldest.
    facade.config = facade.config.model_copy(update={
        "storage": facade.config.storage.model_copy(update={"quota_gb": 0.001})
    })
    snapshot(facade, "old", now_ms() - 10_000, image_bytes=2_000_000)
    snapshot(facade, "new", now_ms(), image_bytes=1_000)
    facade.cleanup()
    assert facade.metadata.get("old") is None


def test_delete_snapshot_removes_vectors_and_files(facade, mock_server):
    from recall.models.snapshot import Snapshot

    client = facade.client
    dimension = asyncio.run(client.probe_dimension())
    from tests.conftest import vector_for_text

    snapshot(facade, "s1", 1000)
    store = facade.vector_store(client.fingerprint(), dimension)
    store.upsert([{"snapshot_id": "s1", "timestamp_ms": 1000, "application": "Terminal",
                   "screen_id": "m0", "vector": vector_for_text("hello")}])
    assert store.count() == 1
    assert facade.delete_snapshot("s1") is True
    assert store.count() == 0
    assert not (facade.data_path / "screenshots/s1.webp").exists()
    assert facade.delete_snapshot("s1") is False


def test_index_stats_and_rebuild(facade):
    async def scenario():
        await facade.rebuild_index()
        return facade.index_stats()

    stats = asyncio.run(scenario())
    assert stats["dimension"] == 64
    assert stats["current_index"]["rows"] == 0
    assert stats["tasks"].get("PENDING", 0) == 0
