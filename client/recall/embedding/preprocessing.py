"""Image preprocessing for model inference (separate from storage encoding)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class PreparedImage:
    jpeg_bytes: bytes
    width: int
    height: int
    original_width: int
    original_height: int
    payload_bytes: int


def decode_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return image.width, image.height


def prepare_image(data: bytes, max_pixels: int, *, quality: int = 85) -> PreparedImage:
    """Downscale to at most ``max_pixels`` while preserving aspect ratio.

    OCR always runs on the original stored screenshot; this is only the model
    input, so a moderate JPEG quality is acceptable.
    """
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        original = (image.width, image.height)
        pixels = image.width * image.height
        if pixels > max_pixels:
            scale = math.sqrt(max_pixels / pixels)
            target = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            image = image.resize(target, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        jpeg = buffer.getvalue()
        return PreparedImage(
            jpeg_bytes=jpeg,
            width=image.width,
            height=image.height,
            original_width=original[0],
            original_height=original[1],
            payload_bytes=len(jpeg),
        )
