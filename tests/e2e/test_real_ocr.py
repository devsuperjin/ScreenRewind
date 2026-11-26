"""Real local OCR + real snapshot storage (no GPU, no desktop required)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from recall.config import AppConfig
from recall.models.snapshot import ScreenFrame
from recall.service.facade import Recall
from tests.conftest import MockEmbeddingServer
from recall.embedding.client import EmbeddingClient

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _font(size: int = 48):
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _frame(text_lines: list[str], ts: int, color=(245, 245, 245)) -> ScreenFrame:
    image = Image.new("RGB", (900, 500), color)
    draw = ImageDraw.Draw(image)
    font = _font()
    for index, line in enumerate(text_lines):
        draw.text((40, 40 + index * 80), line, fill=(10, 10, 10), font=font)
    return ScreenFrame("m0", image.width, image.height, image.tobytes(), ts,
                       application="Terminal", window_title="jenkins build")


@pytest.mark.e2e
def test_real_ocr_pipeline(tmp_path):
    async def scenario():
        config = AppConfig.model_validate({
            "capture": {"enabled": False},
            "storage": {"data_dir": str(tmp_path / "data")},
            "embedding": {"max_image_pixels": 500000},
            "ocr": {"min_confidence": 0.3, "max_retries": 0},
            "privacy": {"require_consent": False},
        })
        server = MockEmbeddingServer()
        client = EmbeddingClient(config.embedding, transport=server.transport())
        facade = Recall(config, client=client, backend=None)
        facade.grant_consent()
        try:
            frame = _frame(["jenkins build failed", "ERROR: GPU initialization error 0x1F"], 1000)
            snapshot = await facade.capture.process_frame(frame)
            assert snapshot is not None
            stored = facade.metadata.get(snapshot.id)
            assert stored.ocr_status == "DONE"
            text = stored.ocr_text.lower()
            assert "jenkins" in text, stored.ocr_text
            assert "gpu" in text and "error" in text, stored.ocr_text
            assert stored.ocr_blocks, "OCR must retain blocks with bboxes"
            assert stored.ocr_blocks[0].bbox

            task = facade.tasks.claim("real-ocr-test")[0]
            await facade.embedding_worker._process(task)
            results = await facade.search("GPU initialization error")
            assert results and results[0].snapshot_id == snapshot.id
        finally:
            await facade.aclose()

    asyncio.run(scenario())
