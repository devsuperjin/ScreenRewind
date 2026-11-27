"""Embedding vector model, fingerprint and validation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

QUERY_TEMPLATE_VERSION = "qwen3-vl-embedding-query-v1"
DOCUMENT_TEMPLATE_VERSION = "qwen3-vl-embedding-document-v2-text-first"
PREPROCESSING_VERSION = "webp-jpeg-maxpixels-v2-4mp"


class EmbeddingValidationError(ValueError):
    """Raised when a server response is not a usable embedding vector."""


@dataclass(frozen=True)
class EmbeddingFingerprint:
    model_id: str
    model_revision: str
    dimension: int
    normalization: str = "l2"
    query_template_version: str = QUERY_TEMPLATE_VERSION
    document_template_version: str = DOCUMENT_TEMPLATE_VERSION
    preprocessing_version: str = PREPROCESSING_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def digest(self) -> str:
        """Stable short hash used for vector table names."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @property
    def index_name(self) -> str:
        return f"vectors_{self.digest}"

    def __str__(self) -> str:  # pragma: no cover - display helper
        return self.digest


def validate_vector(values: object, dimension: int | None = None) -> list[float]:
    """Validate an embedding: finite floats, non-zero norm, expected dimension."""
    if not isinstance(values, (list, tuple)):
        raise EmbeddingValidationError(f"embedding must be a list, got {type(values).__name__}")
    vector = [float(v) for v in values]
    if not vector:
        raise EmbeddingValidationError("embedding is empty")
    if dimension is not None and len(vector) != dimension:
        raise EmbeddingValidationError(
            f"embedding dimension {len(vector)} does not match index dimension {dimension}"
        )
    for value in vector:
        if not math.isfinite(value):
            raise EmbeddingValidationError("embedding contains NaN or Inf")
    norm_sq = sum(v * v for v in vector)
    if norm_sq <= 0.0 or not math.isfinite(norm_sq):
        raise EmbeddingValidationError("embedding has zero norm")
    return vector


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0 or not math.isfinite(norm):
        raise EmbeddingValidationError("cannot normalize a zero-norm embedding")
    return [v / norm for v in vector]
