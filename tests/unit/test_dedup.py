from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from recall.capture.dedup import ChangeDetector, important_text_changed
from recall.config import DeduplicationConfig
from recall.storage.image_store import exact_hash, hamming_distance, perceptual_hash


def _image(text: str = "hello", size=(320, 200)) -> Image.Image:
    image = Image.new("RGB", size, (20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), text, fill=(240, 240, 240))
    return image


def test_exact_hash_deterministic():
    a = _image().tobytes()
    b = _image().tobytes()
    assert exact_hash(a) == exact_hash(b)
    assert exact_hash(a) != exact_hash(_image("other").tobytes())


def test_perceptual_hash_stable_and_sensitive():
    same = perceptual_hash(_image())
    assert same == perceptual_hash(_image())
    other = perceptual_hash(_image("completely different content", size=(320, 200)))
    assert hamming_distance(same, other) > 0


def test_hamming_rejects_length_mismatch():
    with pytest.raises(ValueError):
        hamming_distance("ff", "ffff")


def test_detector_skips_exact_duplicate():
    detector = ChangeDetector(DeduplicationConfig())
    image = _image()
    h = exact_hash(image.tobytes())
    p = perceptual_hash(image)
    first = detector.evaluate("m0", h, p, 1000)
    second = detector.evaluate("m0", h, p, 2000)
    assert first.keep
    assert not second.keep
    assert second.reason == "exact-duplicate"


def test_detector_asks_for_ocr_when_similar():
    detector = ChangeDetector(DeduplicationConfig())
    image = _image()
    p = perceptual_hash(image)
    detector.evaluate("m0", "a", p, 1000, "ERROR 0x1F")
    decision = detector.evaluate("m0", "b", p, 2000)
    assert not decision.keep
    assert decision.reason == "needs-ocr"


def test_detector_keeps_on_ocr_change():
    detector = ChangeDetector(DeduplicationConfig())
    image = _image()
    p = perceptual_hash(image)
    detector.evaluate("m0", "a", p, 1000, "status ok")
    decision = detector.evaluate("m0", "b", p, 2000, "status failed code 502")
    assert decision.keep
    assert decision.reason == "ocr-change"


def test_detector_keeps_keyframe():
    detector = ChangeDetector(DeduplicationConfig(), keyframe_interval_seconds=60)
    image = _image()
    p = perceptual_hash(image)
    detector.evaluate("m0", "a", p, 0, "same")
    decision = detector.evaluate("m0", "a", p, 61_000)
    assert decision.keep
    assert detector.stats.kept_keyframe == 1


def test_important_text_changed():
    assert important_text_changed("status ok", "status ok") is False
    assert important_text_changed("error 404", "error 500") is True
    assert important_text_changed("build passed", "build failed") is True
    assert important_text_changed("", "12345") is True
