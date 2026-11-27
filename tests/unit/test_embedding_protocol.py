from __future__ import annotations

import base64
import math

import pytest

from recall.embedding.protocol import (
    data_url,
    parse_response,
    snapshot_payload,
    text_payload,
)
from recall.models.embedding import (
    EmbeddingFingerprint,
    EmbeddingValidationError,
    l2_normalize,
    validate_vector,
)


def test_text_payload_shape():
    payload = text_payload("m", "hello")
    assert payload == {"model": "m", "input": "hello", "encoding_format": "float"}


def test_snapshot_payload_is_multimodal_messages():
    payload = snapshot_payload("m", b"\xff\xd8jpegbytes", "ERROR 42")
    assert payload["model"] == "m"
    content = payload["messages"][0]["content"]
    # Text first, image last (last-token pooling keeps the visual semantics).
    assert content[0] == {"type": "text", "text": "ERROR 42"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1]) == b"\xff\xd8jpegbytes"
    assert [c["type"] for c in snapshot_payload("m", b"x", "")["messages"][0]["content"]] == [
        "image_url"
    ]


def test_data_url_roundtrip():
    assert data_url(b"abc").endswith(base64.b64encode(b"abc").decode())


def test_parse_response_valid():
    result = parse_response(
        {"object": "list", "data": [{"index": 0, "embedding": [3.0, 4.0]}], "model": "m"}
    )
    assert result.vector == [3.0, 4.0]
    assert result.model == "m"


@pytest.mark.parametrize("embedding", [[float("nan"), 1.0], [float("inf"), 1.0], [0.0, 0.0], []])
def test_parse_response_rejects_invalid_vectors(embedding):
    with pytest.raises(EmbeddingValidationError):
        parse_response({"data": [{"embedding": embedding}]})


def test_parse_response_rejects_dimension_mismatch():
    with pytest.raises(EmbeddingValidationError, match="dimension"):
        parse_response({"data": [{"embedding": [1.0, 2.0]}]}, expected_dimension=3)


def test_validate_vector_numpy_like():
    assert validate_vector([1, 2, 3]) == [1.0, 2.0, 3.0]


def test_l2_normalize():
    normalized = l2_normalize([3.0, 4.0])
    assert math.isclose(sum(v * v for v in normalized), 1.0)
    with pytest.raises(EmbeddingValidationError):
        l2_normalize([0.0, 0.0])


def test_fingerprint_changes_with_model_and_dimension():
    a = EmbeddingFingerprint(model_id="m", model_revision="1", dimension=8)
    b = EmbeddingFingerprint(model_id="m", model_revision="2", dimension=8)
    c = EmbeddingFingerprint(model_id="m", model_revision="1", dimension=16)
    assert len({a.digest, b.digest, c.digest}) == 3
    assert a.index_name == f"vectors_{a.digest}"
