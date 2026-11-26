from __future__ import annotations

import httpx
import pytest

from recall.embedding.client import (
    EmbeddingClient,
    EmbeddingRateLimited,
    EmbeddingRequestRejected,
    EmbeddingUnavailable,
    classify_status,
)
from tests.conftest import MockEmbeddingServer


async def test_embed_text_and_dimension(config, mock_server):
    client = EmbeddingClient(config.embedding, transport=mock_server.transport())
    vector = await client.embed_text("gpu error")
    assert len(vector) == 64
    assert client.dimension == 64
    assert pytest.approx(sum(v * v for v in vector), rel=1e-6) == 1.0
    payload = mock_server.requests[-1]
    assert payload["input"] == "gpu error"
    await client.close()


async def test_embed_snapshot_sends_image_and_text(config, mock_server):
    from PIL import Image
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buffer, format="PNG")
    client = EmbeddingClient(config.embedding, transport=mock_server.transport())
    await client.embed_snapshot(buffer.getvalue(), "jenkins failed")
    payload = mock_server.requests[-1]
    content = payload["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[1] == {"type": "text", "text": "jenkins failed"}
    await client.close()


async def test_missing_api_key_not_sent(config, mock_server):
    client = EmbeddingClient(config.embedding, transport=mock_server.transport())
    assert client._headers() == {"Content-Type": "application/json"}
    await client.close()


async def test_health_check(config):
    server = MockEmbeddingServer()
    client = EmbeddingClient(config.embedding, transport=server.transport())
    assert await client.health_check() is True
    await client.close()


async def test_offline_server_raises_unavailable(config):
    from tests.conftest import FailTransport

    client = EmbeddingClient(config.embedding, transport=FailTransport())
    with pytest.raises(EmbeddingUnavailable):
        await client.embed_text("x")
    await client.close()


async def test_429_and_5xx_are_retryable(config):
    for status, expected in ((429, EmbeddingRateLimited), (503, EmbeddingUnavailable),
                             (500, EmbeddingUnavailable)):
        server = MockEmbeddingServer(fail_status=status)
        client = EmbeddingClient(config.embedding, transport=server.transport())
        with pytest.raises(expected):
            await client.embed_text("x")
        await client.close()


async def test_400_401_403_are_fatal(config):
    for status in (400, 401, 403):
        server = MockEmbeddingServer(fail_status=status)
        client = EmbeddingClient(config.embedding, transport=server.transport())
        with pytest.raises(EmbeddingRequestRejected):
            await client.embed_text("x")
        await client.close()


def test_classify_status():
    assert isinstance(classify_status(503), EmbeddingUnavailable)
    assert isinstance(classify_status(429), EmbeddingRateLimited)
    assert isinstance(classify_status(401), EmbeddingRequestRejected)
    assert classify_status(429, "7").retry_after == 7.0


async def test_non_json_response_rejected(config):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>oops</html>")

    client = EmbeddingClient(config.embedding, transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingRequestRejected):
        await client.embed_text("x")
    await client.close()
