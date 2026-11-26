from __future__ import annotations

import pytest
from PIL import Image

from recall.models.snapshot import ScreenFrame
from recall.storage.image_store import ImageStore, exact_hash, perceptual_hash


def make_frame(text="hello", ts=1_700_000_000_000) -> ScreenFrame:
    image = Image.new("RGB", (200, 100), (30, 30, 30))
    image.paste((250, 250, 250), (10, 10, 100, 40))
    return ScreenFrame(screen_id="m0", width=200, height=100, rgb=image.tobytes(),
                       timestamp_ms=ts, application="Test")


def test_save_and_resolve(tmp_path):
    store = ImageStore(tmp_path, quality=85)
    frame = make_frame()
    saved = store.save_image(frame.to_pil(), "abc123", timestamp_ms=frame.timestamp_ms)
    assert saved.image_path.startswith("screenshots/")
    assert saved.image_path.endswith(".webp")
    assert saved.thumbnail_path.startswith("thumbnails/")
    image_path = store.resolve(saved.image_path)
    assert image_path.exists()
    assert saved.width == 200 and saved.height == 100
    with Image.open(image_path) as image:
        assert image.format == "WEBP"
    thumb = store.resolve(saved.thumbnail_path)
    with Image.open(thumb) as image:
        assert image.width <= 320


def test_delete_and_size(tmp_path):
    store = ImageStore(tmp_path)
    saved = store.save_image(make_frame().to_pil(), "abc", timestamp_ms=0)
    assert store.total_size_bytes() > 0
    assert store.delete_snapshot_files(saved.image_path, saved.thumbnail_path) == 2
    assert store.total_size_bytes() == 0
    assert store.delete(["missing.webp"]) == 0


def test_orphan_detection(tmp_path):
    store = ImageStore(tmp_path)
    saved = store.save_image(make_frame().to_pil(), "abc", timestamp_ms=0)
    orphans = store.orphan_files(set())
    assert saved.image_path in orphans
    assert store.orphan_files({saved.image_path, saved.thumbnail_path}) == []


def test_exact_hash_frame_and_bytes():
    frame = make_frame()
    assert exact_hash(frame) == exact_hash(frame.rgb)


def test_thumbnails_permissions(tmp_path):
    store = ImageStore(tmp_path)
    for directory in ("screenshots", "thumbnails", "vectors"):
        assert oct((tmp_path / directory).stat().st_mode & 0o777) == "0o700"


def test_phash_differs_for_different_images():
    a = Image.new("RGB", (100, 100), (0, 0, 0))
    b = Image.new("RGB", (100, 100), (255, 255, 255))
    assert perceptual_hash(a) != perceptual_hash(b)
