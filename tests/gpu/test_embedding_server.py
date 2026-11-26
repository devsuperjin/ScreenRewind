"""Real-GPU tests: require a running vLLM ROCm embedding server.

These tests are skipped (reported as SKIP, never faked as PASS) when no server is
reachable. Run with:

    RECALL_TEST_EMBEDDING_URL=http://127.0.0.1:8000/v1 \
        uv run pytest -q -m gpu_required
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu_required

BASE_URL = os.environ.get("RECALL_TEST_EMBEDDING_URL", "http://127.0.0.1:8000/v1")


def _server_up() -> bool:
    import httpx

    try:
        response = httpx.get(BASE_URL.replace("/v1", "") + "/health", timeout=3)
    except httpx.HTTPError:
        return False
    return response.status_code < 400


def test_real_embedding_smoke():
    if not _server_up():
        pytest.skip(f"no embedding server at {BASE_URL} (GPU verification NOT RUN)")
    script = Path(__file__).resolve().parents[2] / "server" / "smoke_test.py"
    result = subprocess.run(
        [sys.executable, str(script), "--base-url", BASE_URL],
        capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_text_and_joint_dimensions_match():
    if not _server_up():
        pytest.skip("no embedding server (GPU verification NOT RUN)")
    import asyncio

    from recall.config import AppConfig
    from recall.embedding.client import EmbeddingClient

    async def scenario() -> None:
        config = AppConfig.model_validate({"embedding": {"base_url": BASE_URL}})
        client = EmbeddingClient(config.embedding)
        try:
            text = await client.embed_text("GPU initialization error")
            assert len(text) > 0
            assert all(math.isfinite(v) for v in text)
            dimension = await client.probe_dimension()
            assert dimension == len(text)
            assert client.fingerprint().dimension == dimension
        finally:
            await client.close()

    asyncio.run(scenario())
