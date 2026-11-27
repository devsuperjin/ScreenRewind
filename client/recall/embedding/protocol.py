"""Wire format for the OpenAI-compatible /v1/embeddings endpoint.

Both text queries and (image + OCR) snapshots use the *same* endpoint; the
multimodal form relies on the `messages` extension supported by vLLM's
pooling runner.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

from recall.models.embedding import EmbeddingValidationError, validate_vector


@dataclass(frozen=True)
class EmbeddingResponse:
    vector: list[float]
    model: str
    payload_bytes: int


def data_url(jpeg_bytes: bytes) -> str:
    encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def text_payload(model: str, query: str) -> dict:
    return {
        "model": model,
        "input": query,
        "encoding_format": "float",
    }


MAX_OCR_CHARS = 3000


def snapshot_payload(model: str, jpeg_bytes: bytes, ocr_text: str) -> dict:
    """Image + OCR joint payload.

    OCR text goes *before* the image: with the model's last-token pooling the
    final hidden state then comes from the image tokens, so visual queries are
    not swamped by page chrome/OCR while the text remains in context.
    """
    content: list[dict] = []
    text = (ocr_text or "").strip()[:MAX_OCR_CHARS]
    if text:
        content.append({"type": "text", "text": text})
    content.append({"type": "image_url", "image_url": {"url": data_url(jpeg_bytes)}})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "encoding_format": "float",
    }


def parse_response(payload: object, *, expected_dimension: int | None = None,
                   payload_bytes: int = 0) -> EmbeddingResponse:
    """Parse and validate a standard embeddings response body."""
    if not isinstance(payload, dict):
        raise EmbeddingValidationError("response body is not a JSON object")
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise EmbeddingValidationError("response has no 'data' array")
    first = data[0]
    if not isinstance(first, dict) or "embedding" not in first:
        raise EmbeddingValidationError("response entry has no 'embedding'")
    vector = validate_vector(first["embedding"], expected_dimension)
    model = payload.get("model")
    return EmbeddingResponse(
        vector=vector,
        model=str(model) if model is not None else "",
        payload_bytes=payload_bytes,
    )
