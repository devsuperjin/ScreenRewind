"""Screenshot file storage: WebP originals, thumbnails, quota accounting."""

from __future__ import annotations

import hashlib
import io
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from recall.models.snapshot import ScreenFrame


@dataclass(frozen=True)
class SavedImage:
    image_path: str  # relative to data dir
    thumbnail_path: str | None
    image_hash: str
    width: int
    height: int
    image_bytes: int


def perceptual_hash(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """pHash via 2-D DCT of a grayscale thumbnail (no external dependency)."""
    import numpy as np

    size = hash_size * highfreq_factor
    pixels = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    data = np.asarray(pixels, dtype=np.float64)
    dct = _dct2(data)[:hash_size, :hash_size]
    flat = dct.flatten()
    median = np.median(flat[1:])
    bits = flat > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"


def _dct_matrix(n: int) -> "object":
    import numpy as np

    k = np.arange(n).reshape(-1, 1)
    x = np.arange(n).reshape(1, -1)
    matrix = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    matrix[0, :] = np.sqrt(1.0 / n)
    return matrix


def _dct2(data: "object") -> "object":
    matrix = _dct_matrix(data.shape[0])
    return matrix @ data @ matrix.T


def hamming_distance(hash_a: str, hash_b: str) -> int:
    if len(hash_a) != len(hash_b):
        raise ValueError("hash lengths differ")
    return bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1")


def exact_hash(frame_or_bytes) -> str:
    payload = frame_or_bytes.rgb if isinstance(frame_or_bytes, ScreenFrame) else frame_or_bytes
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


class ImageStore:
    def __init__(self, data_dir: Path, *, image_format: str = "webp", quality: int = 85,
                 thumbnail_width: int = 320) -> None:
        self.data_dir = Path(data_dir)
        self.image_format = "webp"
        self.quality = quality
        self.thumbnail_width = thumbnail_width
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for name in ("screenshots", "thumbnails", "vectors"):
            directory = self.data_dir / name
            directory.mkdir(parents=True, exist_ok=True)
            try:
                directory.chmod(0o700)
            except OSError:  # pragma: no cover - exotic filesystems
                pass

    # -- helpers ---------------------------------------------------------
    def resolve(self, relative_path: str | None) -> Path | None:
        if not relative_path:
            return None
        return self.data_dir / relative_path

    @staticmethod
    def _relative(day: datetime, snapshot_id: str, kind: str, suffix: str) -> str:
        return (
            f"{kind}/{day.astimezone(timezone.utc):%Y/%m/%d}/"
            f"{snapshot_id}{suffix}"
        )

    # -- writes ----------------------------------------------------------
    def save_frame(self, frame: ScreenFrame, snapshot_id: str) -> tuple[SavedImage, Image.Image]:
        image = frame.to_pil()
        return self.save_image(image, snapshot_id, timestamp_ms=frame.timestamp_ms), image

    def save_image(self, image: Image.Image, snapshot_id: str, *,
                   timestamp_ms: int) -> SavedImage:
        image = image.convert("RGB")
        day = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
        image_rel = self._relative(day, snapshot_id, "screenshots", f".{self.image_format}")
        thumb_rel = self._relative(day, snapshot_id, "thumbnails", ".webp")

        buf = io.BytesIO()
        image.save(buf, format="WEBP", quality=self.quality, method=4)
        payload = buf.getvalue()
        image_path = self.data_dir / image_rel
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(payload)
        try:
            image_path.chmod(0o600)
        except OSError:  # pragma: no cover
            pass

        thumbnail = image.copy()
        thumbnail.thumbnail((self.thumbnail_width, self.thumbnail_width * 4),
                            Image.Resampling.LANCZOS)
        thumb_buf = io.BytesIO()
        thumbnail.save(thumb_buf, format="WEBP", quality=70)
        thumb_path = self.data_dir / thumb_rel
        thumb_path.parent.mkdir(parents=True, exist_ok=True)
        thumb_path.write_bytes(thumb_buf.getvalue())

        return SavedImage(
            image_path=image_rel,
            thumbnail_path=thumb_rel,
            image_hash=hashlib.blake2b(payload, digest_size=16).hexdigest(),
            width=image.width,
            height=image.height,
            image_bytes=len(payload),
        )

    # -- deletes ---------------------------------------------------------
    def delete(self, relative_paths: list[str]) -> int:
        removed = 0
        for rel in relative_paths:
            path = self.resolve(rel)
            if path and path.is_file():
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def delete_snapshot_files(self, image_path: str | None, thumbnail_path: str | None) -> int:
        return self.delete([p for p in (image_path, thumbnail_path) if p])

    # -- accounting ------------------------------------------------------
    def total_size_bytes(self) -> int:
        total = 0
        for pattern in ("screenshots/**/*", "thumbnails/**/*"):
            for path in self.data_dir.glob(pattern):
                if path.is_file():
                    total += path.stat().st_size
        return total

    def orphan_files(self, known_paths: set[str]) -> list[str]:
        orphans: list[str] = []
        for pattern in ("screenshots/**/*", "thumbnails/**/*"):
            for path in self.data_dir.glob(pattern):
                if path.is_file():
                    rel = str(path.relative_to(self.data_dir))
                    if rel not in known_paths:
                        orphans.append(rel)
        return orphans

    def remove_empty_dirs(self) -> None:
        for pattern in ("screenshots", "thumbnails"):
            root = self.data_dir / pattern
            if not root.exists():
                continue
            for directory in sorted(root.glob("*/*/*"), reverse=True):
                if directory.is_dir() and not any(directory.iterdir()):
                    shutil.rmtree(directory, ignore_errors=True)
