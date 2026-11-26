from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from recall.config import AppConfig
from recall.embedding.client import EmbeddingClient
from recall.service.facade import Recall
from recall.service.ipc import IPCClient, IPCServer
from tests.conftest import MockEmbeddingServer


def make_config(tmp_path: Path) -> AppConfig:
    return AppConfig.model_validate({
        "capture": {"enabled": False},
        "storage": {"data_dir": str(tmp_path / "data")},
        "embedding": {"max_image_pixels": 100000},
    })


@pytest.fixture
async def ipc(tmp_path):
    server_mock = MockEmbeddingServer()
    client = EmbeddingClient(make_config(tmp_path).embedding,
                             transport=server_mock.transport())
    facade = Recall(make_config(tmp_path), client=client)
    socket_path = tmp_path / "run" / "recall.sock"
    server = IPCServer(facade, socket_path)
    await server.start()
    yield IPCClient(socket_path, timeout=30), facade, socket_path
    await server.stop()
    await facade.aclose()


async def test_status_and_health(ipc):
    client, facade, _ = ipc
    status = await client.call("status")
    assert status["pid"] > 0
    assert "storage" in status
    assert await client.call("health") == {"ok": True}


async def test_socket_permissions(ipc):
    _, _, socket_path = ipc
    assert oct(socket_path.stat().st_mode & 0o777) == "0o600"


async def test_unknown_method_raises(ipc):
    client, _, _ = ipc
    from recall.service.ipc import IPCError

    with pytest.raises(IPCError):
        await client.call("nope")


async def test_search_timeline_delete_cycle(ipc):
    from recall.models.snapshot import Snapshot
    from tests.conftest import vector_for_text

    client, facade, _ = ipc
    facade.metadata.insert(Snapshot(
        id="s1", timestamp_ms=1000, screen_id="m0", image_path="screenshots/s1.webp",
        image_hash="h", perceptual_hash="p", ocr_text="GPU initialization error",
        ocr_status="DONE", application="Terminal",
    ))
    dimension = await facade.client.probe_dimension()
    facade.vector_store(facade.client.fingerprint(), dimension).upsert([
        {"snapshot_id": "s1", "timestamp_ms": 1000, "application": "Terminal",
         "screen_id": "m0", "vector": vector_for_text("GPU initialization error")},
    ])
    results = await client.call("search", {"query": "GPU initialization error", "top_k": 5})
    assert results[0]["snapshot_id"] == "s1"
    timeline = await client.call("timeline", {"start_ms": 0, "end_ms": 5000})
    assert [item["id"] for item in timeline] == ["s1"]
    assert await client.call("applications") == ["Terminal"]
    snapshot = await client.call("snapshot", {"snapshot_id": "s1"})
    assert snapshot["ocr_text"].startswith("GPU")
    assert await client.call("delete", {"snapshot_id": "s1"}) == {"deleted": True}
    assert await client.call("timeline", {"start_ms": 0, "end_ms": 5000}) == []
    assert facade.current_vector_store().count() == 0


async def test_consent_and_pause(ipc):
    client, facade, _ = ipc
    assert (await client.call("consent", {"granted": True}))["consent_granted"] is True
    assert facade.consent_granted() is True
    assert (await client.call("pause"))["paused"] is True
    assert (await client.call("resume"))["paused"] is False
    await client.call("consent", {"granted": False})
    assert facade.consent_granted() is False


async def test_second_client_after_first_closes(tmp_path):
    server_mock = MockEmbeddingServer()
    client = EmbeddingClient(make_config(tmp_path).embedding,
                             transport=server_mock.transport())
    facade = Recall(make_config(tmp_path), client=client)
    socket_path = tmp_path / "recall.sock"
    server = IPCServer(facade, socket_path)
    await server.start()
    try:
        first = IPCClient(socket_path)
        await first.call("status")
        second = IPCClient(socket_path)
        assert (await second.call("status"))["pid"] > 0
    finally:
        await server.stop()
        await facade.aclose()
