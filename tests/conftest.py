"""Shared test fixtures and a deterministic in-process embedding server."""

from __future__ import annotations

import base64
import hashlib
import json
import re

import httpx
import pytest

from recall.config import AppConfig

DIMENSION = 64


def stable_hash(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest()[:8], 16)


def vector_for_text(text: str, dimension: int = DIMENSION) -> list[float]:
    """Bag-of-words hashing embedding, deterministic and L2-normalized."""
    vector = [0.0] * dimension
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    for token in tokens:
        vector[stable_hash(token) % dimension] += 1.0
    # Tiny constant so empty text still yields a valid non-zero vector.
    vector[stable_hash("__empty__") % dimension] += 0.01
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector]


def _text_from_payload(payload: dict) -> str:
    if "input" in payload:
        raw = payload["input"]
        return raw if isinstance(raw, str) else " ".join(str(x) for x in raw)
    parts: list[str] = []
    for message in payload.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
    return "\n".join(parts)


class MockEmbeddingServer:
    """Minimal OpenAI-compatible embeddings server for tests and benchmarks."""

    def __init__(self, *, dimension: int = DIMENSION, fail_first: int = 0,
                 fail_status: int | None = None, model: str = "Qwen/Qwen3-VL-Embedding-2B"):
        self.dimension = dimension
        self.fail_first = fail_first
        self.fail_status = fail_status
        self.model = model
        self.requests: list[dict] = []
        self.failures = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        if path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": self.model}]})
        if path.endswith("/embeddings"):
            if self.fail_first > 0:
                self.fail_first -= 1
                self.failures += 1
                return httpx.Response(503, json={"error": "warming up"})
            if self.fail_status is not None:
                self.failures += 1
                return httpx.Response(self.fail_status, json={"error": "forced failure"})
            payload = json.loads(request.content)
            self.requests.append(payload)
            text = _text_from_payload(payload)
            if text.strip():
                vector = vector_for_text(text, self.dimension)
            else:
                image = base64.b64encode(request.content).decode()
                vector = vector_for_text("image " + image[:200], self.dimension)
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": vector}],
                "model": payload.get("model", self.model),
            })
        return httpx.Response(404, json={"error": "not found"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


class FailTransport(httpx.AsyncBaseTransport):
    """Transport that always raises a connection error (server offline)."""

    async def handle_async_request(self, request):
        raise httpx.ConnectError("connection refused", request=request)


@pytest.fixture
def mock_server() -> MockEmbeddingServer:
    return MockEmbeddingServer()


@pytest.fixture
def config(tmp_path) -> AppConfig:
    return AppConfig.model_validate({
        "capture": {"enabled": True, "backend": "mock", "interval_seconds": 0.05,
                    "max_queue_size": 4, "keyframe_interval_seconds": 60},
        "storage": {"data_dir": str(tmp_path / "data"), "quota_gb": 1},
        "embedding": {"base_url": "http://127.0.0.1:8000/v1", "max_image_pixels": 400000},
        "privacy": {"require_consent": True},
    })


@pytest.fixture
def embedding_client(config, mock_server):
    from recall.embedding.client import EmbeddingClient

    client = EmbeddingClient(config.embedding, transport=mock_server.transport())
    return client


@pytest.fixture
def fake_ocr_result():
    from recall.models.snapshot import OCRBlock, OCRResult

    return OCRResult(
        text="ERROR: GPU initialization error code 0x1F",
        blocks=[OCRBlock(text="ERROR: GPU initialization error code 0x1F", confidence=0.95,
                         bbox=[(10, 10), (300, 10), (300, 30), (10, 30)])],
        duration_ms=12.0,
        model_version="test",
    )


def pytest_collection_modifyitems(config, items):
    """Tag tests by directory so CI can select UNIT / INTEGRATION / E2E tiers."""
    for item in items:
        path = str(item.fspath).replace("\\", "/")
        if "/tests/unit/" in path:
            item.add_marker(pytest.mark.unit)
        elif "/tests/integration/" in path:
            item.add_marker(pytest.mark.integration)
        elif "/tests/e2e/" in path:
            item.add_marker(pytest.mark.e2e)
        elif "/tests/desktop/" in path:
            item.add_marker(pytest.mark.desktop_required)
        elif "/tests/gpu/" in path:
            item.add_marker(pytest.mark.gpu_required)
