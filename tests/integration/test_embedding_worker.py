from __future__ import annotations

import asyncio
import io

import pytest
from PIL import Image

from recall.config import AppConfig
from recall.embedding.client import EmbeddingClient
from recall.models.snapshot import Snapshot
from recall.service.facade import Recall
from tests.conftest import FailTransport, MockEmbeddingServer, vector_for_text


def make_config(tmp_path) -> AppConfig:
    return AppConfig.model_validate({
        "capture": {"enabled": False},
        "storage": {"data_dir": str(tmp_path / "data")},
        "embedding": {"max_image_pixels": 200000},
    })


def add_snapshot(facade: Recall, sid: str, ocr_text: str, ts: int = 1000) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (80, 60), (30, 30, 30)).save(buffer, format="PNG")
    saved = facade.images.save_image(Image.open(io.BytesIO(buffer.getvalue())), sid,
                                     timestamp_ms=ts)
    facade.metadata.insert(Snapshot(
        id=sid, timestamp_ms=ts, screen_id="m0", image_path=saved.image_path,
        thumbnail_path=saved.thumbnail_path, image_hash=saved.image_hash,
        perceptual_hash="p", ocr_text=ocr_text, ocr_status="DONE",
        application="Terminal", width=saved.width, height=saved.height,
    ))


async def test_worker_indexes_pending_snapshot(tmp_path, mock_server):
    config = make_config(tmp_path)
    client = EmbeddingClient(config.embedding, transport=mock_server.transport())
    facade = Recall(config, client=client)
    try:
        add_snapshot(facade, "s1", "ERROR: GPU initialization error code 0x1F")
        facade.tasks.enqueue("s1", facade.task_key(), max_attempts=3)
        task = facade.tasks.claim("test-worker")[0]
        await facade.embedding_worker._process(task)
        assert facade.metadata.get("s1").embedding_status == "DONE"
        assert facade.tasks.count("DONE") == 1
        store = facade.current_vector_store()
        assert store is not None and store.count() == 1
        assert len(mock_server.requests) == 1
        payload = mock_server.requests[0]
        assert payload["messages"][0]["content"][0]["text"].startswith("ERROR")
        row = facade.db.query_one(
            "SELECT embedding_width, embedding_height, embedding_payload_bytes,"
            " width, height FROM snapshots WHERE id='s1'"
        )
        assert row["embedding_width"] > 0 and row["embedding_height"] > 0
        assert row["embedding_payload_bytes"] > 0
        assert row["width"] == 80 and row["height"] == 60
    finally:
        await facade.aclose()


async def test_worker_keeps_task_pending_when_offline(tmp_path):
    config = make_config(tmp_path)
    client = EmbeddingClient(config.embedding, transport=FailTransport())
    facade = Recall(config, client=client)
    try:
        add_snapshot(facade, "s1", "some text")
        facade.tasks.enqueue("s1", facade.task_key(), max_attempts=3)
        task = facade.tasks.claim("w")[0]
        await facade.embedding_worker._process(task)
        assert facade.tasks.count("PENDING") == 1
        assert facade.metadata.get("s1").embedding_status == "PENDING"
    finally:
        await facade.aclose()


async def test_worker_recovers_after_server_returns(tmp_path):
    config = make_config(tmp_path)
    server = MockEmbeddingServer()
    client = EmbeddingClient(config.embedding, transport=server.transport())
    facade = Recall(config, client=client)
    try:
        add_snapshot(facade, "s1", "jenkins gpu error")
        facade.tasks.enqueue("s1", facade.task_key())
        task = facade.tasks.claim("w")[0]
        # Simulate offline by closing the transport issue: use a second worker with
        # a failing client on the same stores.
        from recall.embedding.client import EmbeddingClient as Client
        from recall.embedding.worker import EmbeddingWorker

        offline = Client(config.embedding, transport=FailTransport())
        worker = EmbeddingWorker(config, offline, facade.metadata, facade.tasks,
                                 facade.images, facade.vector_store)
        await worker._process(task)
        assert facade.tasks.count("PENDING") == 1
        await offline.close()
        facade.tasks.db.execute("UPDATE embedding_tasks SET next_attempt_ms=0")
        task = facade.tasks.claim("w2")[0]
        await facade.embedding_worker._process(task)
        assert facade.tasks.count("DONE") == 1
        assert facade.metadata.get("s1").embedding_status == "DONE"
    finally:
        await facade.aclose()


async def test_deleted_snapshot_is_not_indexed(tmp_path, mock_server):
    config = make_config(tmp_path)
    client = EmbeddingClient(config.embedding, transport=mock_server.transport())
    facade = Recall(config, client=client)
    try:
        add_snapshot(facade, "s1", "some text")
        facade.tasks.enqueue("s1", facade.task_key())
        task = facade.tasks.claim("w")[0]
        facade.delete_snapshot("s1")
        await facade.embedding_worker._process(task)
        await facade.client.probe_dimension()
        store = facade.current_vector_store()
        assert store is not None and store.count() == 0
        assert facade.tasks.count("DONE") == 0
    finally:
        await facade.aclose()


async def test_fatal_error_marks_snapshot_failed(tmp_path):
    config = make_config(tmp_path)
    server = MockEmbeddingServer(fail_status=401)
    client = EmbeddingClient(config.embedding, transport=server.transport())
    facade = Recall(config, client=client)
    try:
        add_snapshot(facade, "s1", "text")
        facade.tasks.enqueue("s1", facade.task_key())
        task = facade.tasks.claim("w")[0]
        await facade.embedding_worker._process(task)
        assert facade.metadata.get("s1").embedding_status == "FAILED"
        assert facade.tasks.count("FAILED") == 1
        assert facade.tasks.claim("w2") == []
    finally:
        await facade.aclose()
