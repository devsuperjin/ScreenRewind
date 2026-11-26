from __future__ import annotations

from PIL import Image

from recall.capture.privacy import (
    PrivacyFilter,
    redact_image,
    scan_text,
    screen_locked,
)
from recall.config import PrivacyConfig
from recall.models.snapshot import OCRBlock


def test_excluded_application_and_patterns():
    privacy = PrivacyFilter(PrivacyConfig(
        excluded_applications=["keepassxc", "*bank*"],
        excluded_window_patterns=[r".*1Password.*", "secret window"],
    ))
    assert privacy.is_window_excluded("KeePassXC", "vault")
    assert privacy.is_window_excluded("my-bank-app", None)
    assert privacy.is_window_excluded("firefox", "Login - 1Password")
    assert privacy.is_window_excluded("firefox", "secret window")
    assert not privacy.is_window_excluded("firefox", "python docs")


def test_scan_detects_secrets():
    text = "export AWS_KEY=AKIAIOSFODNN7EXAMPLE\npassword: hunter2xyz"
    kinds = {match.kind for match in scan_text(text)}
    assert "aws-access-key" in kinds
    assert "password" in kinds


def test_luhn_filters_false_positive_cards():
    assert scan_text("4111 1111 1111 1111")
    assert not scan_text("1234 5678 9012 3456")


def test_redact_ocr_masks_blocks():
    blocks = [
        OCRBlock("hello world", 0.9, [(0, 0), (10, 0), (10, 10), (0, 10)]),
        OCRBlock("password: hunter2", 0.9, [(0, 20), (10, 20), (10, 30), (0, 30)]),
    ]
    result = PrivacyFilter(PrivacyConfig()).redact_ocr(blocks)
    assert result.masked_blocks == [1]
    assert "[REDACTED]" in result.text
    assert "hunter2" not in result.text


def test_redact_image_paints_blocks():
    image = Image.new("RGB", (40, 40), (255, 255, 255))
    block = OCRBlock("secret", 0.9, [(5, 5), (25, 5), (25, 20), (5, 20)])
    masked = redact_image(image, [block], [0])
    assert masked.getpixel((10, 10)) == (0, 0, 0)
    assert image.getpixel((10, 10)) == (255, 255, 255)


def test_screen_locked_returns_bool():
    assert isinstance(screen_locked(), bool)
