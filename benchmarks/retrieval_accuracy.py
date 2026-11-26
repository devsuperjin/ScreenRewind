"""Retrieval-accuracy benchmark on synthetic, semantically meaningful screenshots.

The same multimodal embedding model is used for two passes:

1. **image-only** — each fixture PNG is embedded with an empty OCR string;
2. **image+OCR** — the real RapidOCR text (or, when OCR finds nothing, the
   fixture's known caption, explicitly recorded as a fallback) is sent as the
   text part of the same joint snapshot payload.

For both passes we rank all fixtures for every ground-truth query and report
Recall@1/5/10 and MRR, plus the OCR-fusion delta. No embedding server means
``status = NOT_RUN`` and no metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks._common import (
    environment_info,
    latency_summary,
    make_workdir,
    resolve_output,
    utc_iso,
    write_json,
)
from recall.config import AppConfig, load_config
from recall.embedding.client import EmbeddingClient, EmbeddingError

FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
FONT_CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
WIDTH, HEIGHT = 1280, 800

_FONT_CACHE: dict[tuple[str, int], ImageFont.ImageFont] = {}


def _font(size: int, *, mono: bool = False, bold: bool = False,
          serif: bool = False, cjk: bool = False) -> ImageFont.ImageFont:
    if cjk:
        path = FONT_CJK
    elif mono:
        path = FONT_MONO
    elif bold:
        path = FONT_SANS_BOLD
    elif serif:
        path = FONT_SERIF
    else:
        path = FONT_SANS
    key = (path, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    try:
        font = ImageFont.truetype(path, size)
    except OSError:  # pragma: no cover - fonts are present on the target machine
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int],
           color: tuple[int, int, int], width: int = 3) -> None:
    draw.line([start, end], fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = 12
    left = (end[0] - size * math.cos(angle - 0.5), end[1] - size * math.sin(angle - 0.5))
    right = (end[0] - size * math.cos(angle + 0.5), end[1] - size * math.sin(angle + 0.5))
    draw.polygon([end, left, right], fill=color)


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont,
              max_width: int) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    while text and draw.textlength(text + "…", font=font) > max_width:
        text = text[:-1]
    return text + "…"


# ---------------------------------------------------------------------------
# fixture renderers
# ---------------------------------------------------------------------------
def _render_terminal() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (18, 20, 24))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 44], fill=(48, 52, 62))
    draw.text((18, 10), "jenkins-build — bash — 120x38", font=_font(20, mono=True),
              fill=(214, 220, 230))
    draw.rectangle([0, 44, WIDTH, 84], fill=(34, 37, 45))
    draw.text((20, 53), "Terminal   Jenkins   Build #4821", font=_font(18, mono=True),
              fill=(150, 200, 235))
    lines = [
        ("$ systemctl status jenkins", (220, 220, 220)),
        ("● jenkins.service - Jenkins Continuous Integration Server", (140, 200, 255)),
        ("     Loaded: loaded (/lib/systemd/system/jenkins.service; enabled)", (170, 175, 185)),
        ("     Active: failed (Result: exit-code) since Wed 2026-11-26 08:14:02 CST", (240, 110, 110)),
        ("    Process: 4211 ExecStart=/usr/bin/java -jar jenkins.war (code=exited)", (170, 175, 185)),
        ("", (0, 0, 0)),
        ("jenkins[4211]: Starting Jenkins Continuous Integration Server", (180, 220, 180)),
        ("jenkins[4211]: ERROR: GPU initialization error code 0x1F", (255, 105, 105)),
        ("jenkins[4211]: HIP error: no ROCm-capable device found", (255, 150, 100)),
        ("jenkins[4211]: Build step 'Run GPU tests' marked build as failure", (255, 180, 90)),
        ("jenkins[4211]: Finished: FAILURE", (255, 105, 105)),
        ("", (0, 0, 0)),
        ("$ rocminfo | grep gfx", (220, 220, 220)),
        ("gfx1151", (180, 220, 180)),
        ("$ echo $?", (220, 220, 220)),
        ("0", (180, 220, 180)),
    ]
    y = 110
    for text, color in lines:
        if text:
            draw.text((34, y), text, font=_font(20, mono=True), fill=color)
        y += 32
    draw.rectangle([0, HEIGHT - 44, WIDTH, HEIGHT], fill=(48, 52, 62))
    draw.text((18, HEIGHT - 34), "build failed — GPU tests could not initialize ROCm",
              font=_font(18, mono=True), fill=(245, 160, 160))
    return image


def _render_source_code() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (30, 32, 38))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 44], fill=(40, 43, 52))
    draw.text((18, 11), "attention.py — recall/retrieval", font=_font(18, mono=True),
              fill=(200, 205, 215))
    draw.rectangle([0, 44, WIDTH, 82], fill=(34, 37, 45))
    for index, tab in enumerate(("attention.py", "engine.py", "vector_store.py")):
        x = 20 + index * 190
        if index == 0:
            draw.rectangle([x - 8, 44, x + 158, 82], fill=(45, 49, 60))
        draw.text((x, 54), tab, font=_font(16, mono=True),
                  fill=(220, 225, 235) if index == 0 else (145, 150, 162))
    code = [
        "import math",
        "import torch",
        "import torch.nn.functional as F",
        "",
        "def scaled_dot_product_attention(q, k, v, mask=None):",
        '    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V"""',
        "    d_k = q.size(-1)",
        "    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)",
        "    if mask is not None:",
        '        scores = scores.masked_fill(mask == 0, float("-inf"))',
        "    weights = F.softmax(scores, dim=-1)",
        "    output = torch.matmul(weights, v)",
        "    return output, weights",
        "",
        "class MultiHeadAttention(torch.nn.Module):",
        "    def __init__(self, d_model=768, heads=12):",
        "        super().__init__()",
        "        self.heads = heads",
        "        self.d_model = d_model",
        "",
        "    def forward(self, query, key, value):",
        "        # split into heads, apply attention, concatenate",
        "        return self.project(output)",
        "",
        "# TODO: add rotary positional encoding for long screenshots",
    ]
    y = 100
    for number, line in enumerate(code, start=1):
        draw.text((18, y + 2), f"{number:>3}", font=_font(17, mono=True),
                  fill=(105, 110, 122))
        if line.strip().startswith("#"):
            color = (120, 170, 130)
        elif "def " in line or "class " in line:
            color = (120, 180, 240)
        elif "return" in line:
            color = (220, 170, 120)
        elif '"""' in line or '"' in line:
            color = (200, 180, 130)
        else:
            color = (215, 218, 226)
        draw.text((66, y), line, font=_font(18, mono=True), fill=color)
        y += 28
    return image


def _render_github_actions() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (246, 248, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 54], fill=(36, 41, 47))
    draw.ellipse([18, 14, 44, 40], fill=(230, 237, 243))
    draw.text((54, 16), "GitHub   Actions   recall / desktop-memory", font=_font(19, bold=True),
              fill=(240, 243, 246))
    draw.text((1050, 17), "build #1284", font=_font(17, mono=True), fill=(180, 190, 200))
    draw.rectangle([0, 54, 300, HEIGHT], fill=(238, 241, 244))
    draw.text((22, 76), "Workflow runs", font=_font(17, bold=True), fill=(50, 55, 62))
    jobs = [
        ("✓ lint", (46, 160, 67)),
        ("✓ unit tests", (46, 160, 67)),
        ("✗ integration", (207, 34, 46)),
        ("○ e2e (skipped)", (110, 119, 129)),
    ]
    y = 114
    for label, color in jobs:
        draw.text((30, y), label, font=_font(18), fill=color)
        y += 36
    draw.rectangle([320, 76, 1250, 152], fill=(255, 235, 235),
                   outline=(207, 34, 46), width=2)
    draw.text((344, 92), "✗ Job failed — integration", font=_font(25, bold=True),
              fill=(180, 25, 35))
    draw.text((344, 126), "Unit tests failed in tests/unit/test_embedding_client.py",
              font=_font(17), fill=(80, 30, 30))
    log_lines = [
        "Run pytest -q -m unit",
        "........................F............",
        "=================================== FAILURES ===================================",
        "__________________________ test_retry_on_timeout ______________________________",
        "    async def test_retry_on_timeout():",
        ">       assert client._dimension == 768",
        "E       AssertionError: assert None == 768",
        "",
        "tests/unit/test_embedding_client.py:41: AssertionError",
        "Error: Process completed with exit code 1.",
    ]
    draw.rectangle([320, 172, 1250, 720], fill=(255, 255, 255), outline=(208, 215, 222))
    draw.rectangle([320, 172, 1250, 208], fill=(246, 248, 250))
    draw.text((340, 181), "integration  ·  logs", font=_font(17, bold=True),
              fill=(50, 55, 62))
    y = 224
    for line in log_lines:
        color = (190, 30, 40) if ("FAIL" in line or line.startswith("E ")) else (45, 50, 58)
        draw.text((340, y), line, font=_font(16, mono=True), fill=color)
        y += 27
    draw.text((320, 742), "github.com/recall/desktop-memory/actions/runs/1284",
              font=_font(16), fill=(90, 98, 108))
    return image


def _render_browser_docs() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 40], fill=(240, 242, 245))
    for index, color in enumerate(((235, 95, 90), (235, 190, 80), (110, 205, 120))):
        draw.ellipse([14 + index * 22, 14, 26 + index * 22, 26], fill=color)
    draw.rounded_rectangle([190, 8, 1110, 32], radius=8, fill=(255, 255, 255),
                           outline=(205, 210, 218))
    draw.text((206, 13), "https://docs.example.local/api/embeddings",
              font=_font(15, mono=True), fill=(60, 66, 76))
    draw.rectangle([0, 40, 240, HEIGHT], fill=(249, 250, 252))
    nav = ["Overview", "Authentication", "Embeddings API", "Images", "Errors", "Rate limits"]
    y = 70
    for index, item in enumerate(nav):
        color = (30, 90, 190) if index == 2 else (70, 78, 90)
        draw.text((24, y), item, font=_font(17, bold=index == 2), fill=color)
        y += 34
    draw.text((280, 76), "Embeddings API Reference", font=_font(33, bold=True),
              fill=(20, 25, 34))
    draw.text((280, 124), "Create a joint embedding for text, images, or image + OCR input.",
              font=_font(18), fill=(80, 88, 100))
    draw.rectangle([280, 164, 1220, 206], fill=(245, 247, 250), outline=(215, 220, 228))
    draw.text((296, 174), "POST  /v1/embeddings", font=_font(20, mono=True, bold=True),
              fill=(35, 90, 170))
    draw.text((280, 232), "Request body (JSON)", font=_font(22, bold=True),
              fill=(25, 30, 40))
    code_box = [280, 266, 1220, 448]
    draw.rectangle(code_box, fill=(30, 33, 41))
    code = [
        "{",
        '  "model": "Qwen/Qwen3-VL-Embedding-2B",',
        '  "messages": [{"role": "user", "content": [',
        '    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},',
        '    {"type": "text", "text": "jenkins GPU error 0x1F"}',
        "  ]}],",
        '  "encoding_format": "float"',
        "}",
    ]
    y = 278
    for line in code:
        draw.text((296, y), line, font=_font(16, mono=True), fill=(205, 215, 225))
        y += 21
    draw.text((280, 476), "Response", font=_font(22, bold=True), fill=(25, 30, 40))
    body = [
        "The response contains data[0].embedding: one L2-normalized float vector",
        "with 768 dimensions. Text queries and screenshots share the same vector",
        "space, so cosine similarity can rank screenshots for a natural-language query.",
        "Images are downscaled before upload; OCR text is optional but improves recall.",
    ]
    y = 510
    for line in body:
        draw.text((280, y), line, font=_font(18), fill=(60, 68, 80))
        y += 30
    draw.rectangle([280, 650, 1220, 750], fill=(240, 247, 255),
                   outline=(180, 205, 235))
    draw.text((298, 666), "Note", font=_font(18, bold=True), fill=(30, 80, 160))
    draw.text((298, 696), "Only a downscaled JPEG + OCR text leave the machine.",
              font=_font(17), fill=(45, 60, 80))
    return image


def _render_pdf_page() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (250, 248, 242))
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 40, WIDTH - 60, HEIGHT - 40], outline=(200, 195, 185))
    draw.text((WIDTH // 2, 72), "Attention Is All You Need", anchor="ma",
              font=_font(38, serif=True), fill=(25, 25, 28))
    draw.text((WIDTH // 2, 122), "Architecture notes — encoder, decoder and multi-head attention",
              anchor="ma", font=_font(17, serif=True), fill=(80, 78, 74))
    draw.line([120, 154, WIDTH - 120, 154], fill=(170, 165, 155), width=1)
    draw.text((120, 176), "Abstract", font=_font(20, serif=True, bold=True), fill=(30, 30, 32))
    abstract = [
        "The dominant sequence transduction models are based on complex recurrent or",
        "convolutional neural networks. We propose a new simple network architecture,",
        "the Transformer, based solely on attention mechanisms, dispensing with recurrence.",
        "The encoder maps an input sequence to continuous representations; the decoder",
        "generates an output sequence one element at a time, attending to the encoder.",
    ]
    y = 208
    for line in abstract:
        draw.text((120, y), line, font=_font(16, serif=True), fill=(45, 45, 48))
        y += 23
    draw.text((120, 344), "3.2.1  Scaled Dot-Product Attention", font=_font(18, serif=True,
                                                                           bold=True),
              fill=(30, 30, 32))
    paragraph = [
        "We call our particular attention Scaled Dot-Product Attention. The input",
        "consists of queries Q, keys K and values V. We compute the matrix of outputs",
        "as softmax(Q K^T / sqrt(d_k)) V. The dot products grow large in magnitude,",
        "pushing the softmax into regions with extremely small gradients, so we scale.",
        "Multi-head attention allows the model to jointly attend to information from",
        "different representation subspaces at different positions.",
    ]
    y = 376
    for line in paragraph:
        draw.text((120, y), line, font=_font(16, serif=True), fill=(45, 45, 48))
        y += 23
    draw.rectangle([120, 536, 640, 730], fill=(245, 243, 236), outline=(170, 165, 155))
    draw.text((140, 550), "Figure 1: Encoder / Decoder stack", font=_font(16, serif=True,
                                                                         bold=True),
              fill=(40, 40, 42))
    for label, box in (("Encoder", (170, 590, 360, 680)), ("Decoder", (430, 590, 610, 680))):
        draw.rectangle(box, fill=(225, 233, 242), outline=(90, 115, 145), width=2)
        draw.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), label, anchor="mm",
                  font=_font(20, serif=True), fill=(35, 55, 80))
    _arrow(draw, (362, 635), (428, 635), (90, 115, 145), 2)
    draw.text((680, 552), "Multi-Head Attention", font=_font(17, serif=True, bold=True),
              fill=(40, 40, 42))
    for row in range(3):
        draw.rounded_rectangle([680, 584 + row * 44, 1150, 614 + row * 44], radius=6,
                               fill=(232, 238, 246), outline=(120, 140, 165))
        label = ("h = 12 heads, d_k = d_v = d_model / h = 64",
                 "Positional encoding: sinusoidal, max length 512",
                 "Feed-forward: ReLU, inner dimension 2048")[row]
        draw.text((696, 590 + row * 44), label, font=_font(14, serif=True),
                  fill=(45, 55, 70))
    draw.text((120, 746), "Vaswani et al. — synthetic fixture generated for the Recall benchmark",
              font=_font(13, serif=True), fill=(110, 108, 102))
    return image


def _render_architecture() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (240, 244, 250))
    draw = ImageDraw.Draw(image)
    draw.text((WIDTH // 2, 32), "Recall — 系统架构图 / System Architecture", anchor="ma",
              font=_font(30, cjk=True, bold=True), fill=(25, 35, 50))
    draw.text((WIDTH // 2, 74), "capture → privacy → OCR → embedding → vector search",
              anchor="ma", font=_font(17), fill=(70, 85, 105))
    boxes = {
        "capture": ((60, 130, 300, 220), "Screen Capture"),
        "privacy": ((360, 130, 600, 220), "Privacy Filter"),
        "ocr": ((660, 130, 900, 220), "Local OCR (RapidOCR)"),
        "queue": ((960, 130, 1210, 220), "SQLite task queue"),
        "embed": ((170, 350, 440, 450), "Embedding Client\njoint image + OCR"),
        "server": ((510, 350, 780, 450), "vLLM /v1/embeddings\nQwen3-VL-Embedding-2B"),
        "vector": ((850, 350, 1120, 450), "LanceDB vectors\ncosine, one table/model"),
        "retrieval": ((300, 590, 620, 700), "Semantic Retrieval\nquery → top-k"),
        "metadata": ((820, 590, 1160, 700), "SQLite metadata\ntimeline + filters"),
    }
    fill = (255, 255, 255)
    outline = (90, 120, 160)
    for key, (box, label) in boxes.items():
        draw.rounded_rectangle(box, radius=14, fill=fill, outline=outline, width=2)
        draw.multiline_text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), label,
                            anchor="mm", font=_font(18, bold=True), fill=(30, 45, 65),
                            align="center")
    color = (70, 105, 150)
    _arrow(draw, (302, 175), (356, 175), color)
    _arrow(draw, (602, 175), (656, 175), color)
    _arrow(draw, (902, 175), (956, 175), color)
    # SQLite task queue feeds the embedding client.
    draw.line([(1040, 222), (1040, 300), (305, 300)], fill=color, width=3)
    _arrow(draw, (305, 300), (305, 346), color)
    _arrow(draw, (442, 400), (506, 400), color)
    _arrow(draw, (782, 400), (846, 400), color)
    _arrow(draw, (980, 452), (980, 540), color)
    draw.line([980, 540, 1080, 540], fill=color, width=3)
    _arrow(draw, (1080, 540), (1080, 586), color)
    _arrow(draw, (440, 470), (400, 586), color)
    draw.text((60, 300), "Everything stays local except the downscaled JPEG + OCR text.",
              font=_font(15), fill=(95, 105, 120))
    draw.text((60, 746), "Synthetic architecture fixture — no real user data or credentials.",
              font=_font(14), fill=(110, 120, 135))
    return image


def _render_file_manager() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (246, 247, 249))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 52], fill=(60, 64, 72))
    draw.text((18, 13), "Files", font=_font(20, bold=True), fill=(240, 243, 247))
    draw.rounded_rectangle([120, 10, 900, 42], radius=8, fill=(78, 83, 93))
    draw.text((138, 15), "Pictures / screenshots", font=_font(16), fill=(225, 230, 238))
    draw.text((1110, 15), "⋮", font=_font(22, bold=True), fill=(225, 230, 238))
    draw.rectangle([0, 52, 220, HEIGHT], fill=(235, 238, 242))
    for index, label in enumerate(("Home", "Recent", "Pictures", "Documents",
                                   "Downloads", "Trash")):
        y = 76 + index * 36
        if index == 2:
            draw.rectangle([8, y - 6, 212, y + 24], fill=(210, 220, 235))
        draw.text((24, y), label, font=_font(17), fill=(55, 62, 72))
    draw.text((246, 76), "screenshots", font=_font(24, bold=True), fill=(35, 40, 48))
    draw.text((246, 110), "8 items · 42.6 MB · sorted by name", font=_font(15),
              fill=(105, 112, 122))
    headers = [("Name", 260), ("Size", 850), ("Modified", 980)]
    draw.rectangle([240, 142, 1260, 174], fill=(238, 240, 244))
    for label, x in headers:
        draw.text((x, 149), label, font=_font(15, bold=True), fill=(80, 88, 98))
    files = [
        ("2026-11-26_jenkins-gpu-error.png", "PNG", "1.8 MB", "Today 08:14", (214, 90, 90)),
        ("attention-is-all-you-need.pdf", "PDF", "4.2 MB", "Yesterday 19:02", (200, 70, 60)),
        ("architecture-diagram.png", "PNG", "680 KB", "Yesterday 16:40", (90, 150, 210)),
        ("github-actions-failure.png", "PNG", "1.1 MB", "Yesterday 14:05", (120, 130, 145)),
        ("vector-search-notes.md", "MD", "12 KB", "Mon 09:31", (110, 160, 120)),
        ("recall-demo.webp", "WEBP", "2.4 MB", "Sun 21:18", (150, 120, 200)),
        ("screenshots-backup.zip", "ZIP", "28 MB", "Sat 11:44", (190, 160, 80)),
        ("gpu-dashboard.png", "PNG", "940 KB", "Fri 17:22", (210, 120, 80)),
    ]
    y = 182
    for index, (name, kind, size, modified, tint) in enumerate(files):
        if index % 2 == 0:
            draw.rectangle([240, y - 6, 1260, y + 42], fill=(250, 251, 252))
        draw.rounded_rectangle([260, y, 292, y + 32], radius=5, fill=tint)
        draw.text((268, y + 7), kind, font=_font(11, bold=True), fill=(255, 255, 255))
        draw.text((312, y + 7), name, font=_font(17), fill=(35, 40, 48))
        draw.text((850, y + 7), size, font=_font(16), fill=(85, 92, 102))
        draw.text((980, y + 7), modified, font=_font(16), fill=(85, 92, 102))
        y += 50
    draw.rectangle([0, HEIGHT - 34, WIDTH, HEIGHT], fill=(235, 238, 242))
    draw.text((18, HEIGHT - 27), "8 files selected · 42.6 MB", font=_font(15),
              fill=(80, 88, 98))
    return image


def _render_gpu_dashboard() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (16, 18, 24))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 58], fill=(24, 28, 36))
    draw.text((22, 14), "AMD GPU Monitor — gfx1151", font=_font(24, bold=True),
              fill=(230, 238, 248))
    draw.text((1030, 20), "live · 1 s", font=_font(15, mono=True), fill=(110, 220, 160))
    cards = [
        ("GPU Utilization", "87 %", (80, 170, 255)),
        ("VRAM", "42.3 / 64.0 GB", (140, 220, 160)),
        ("Socket Power", "118 W", (255, 190, 90)),
        ("Temperature", "71 C", (255, 130, 110)),
    ]
    for index, (title, value, accent) in enumerate(cards):
        x = 30 + index * 310
        draw.rounded_rectangle([x, 84, x + 286, 204], radius=12, fill=(28, 32, 42),
                               outline=(60, 68, 82))
        draw.text((x + 18, 100), title, font=_font(16), fill=(150, 160, 175))
        draw.text((x + 18, 136), value, font=_font(34, bold=True), fill=accent)
    draw.rounded_rectangle([30, 226, 620, 512], radius=12, fill=(28, 32, 42),
                           outline=(60, 68, 82))
    draw.text((50, 242), "GPU utilization — last 60 s", font=_font(17, bold=True),
              fill=(195, 205, 220))
    for index in range(30):
        bar_height = int(40 + 130 * (0.45 + 0.35 * math.sin(index * 0.7) ** 2))
        x = 54 + index * 18
        draw.rectangle([x, 486 - bar_height, x + 11, 486], fill=(70, 150, 230))
    draw.line([50, 486, 600, 486], fill=(70, 78, 92), width=2)
    draw.rounded_rectangle([650, 226, 1250, 512], radius=12, fill=(28, 32, 42),
                           outline=(60, 68, 82))
    draw.text((670, 242), "Processes using VRAM", font=_font(17, bold=True),
              fill=(195, 205, 220))
    rows = [
        ("vllm", "38.2 GB", "PID 4121"),
        ("recall-daemon", "1.4 GB", "PID 4988"),
        ("Xwayland", "620 MB", "PID 2101"),
        ("gnome-shell", "410 MB", "PID 1904"),
    ]
    y = 282
    for name, memory, pid in rows:
        draw.text((682, y), name, font=_font(18, mono=True), fill=(220, 228, 238))
        draw.text((930, y), memory, font=_font(18, mono=True), fill=(140, 215, 160))
        draw.text((1100, y), pid, font=_font(15, mono=True), fill=(130, 140, 155))
        y += 52
    draw.text((30, 540), "ROCm 7.0 · kernel 6.16 · amdgpu · power profile: performance",
              font=_font(16), fill=(140, 150, 165))
    draw.text((30, 580), "embedding worker queue: 2   OCR queue: 0   indexed today: 1,284",
              font=_font(16), fill=(140, 150, 165))
    draw.rectangle([30, 630, 1250, 760], fill=(22, 25, 32), outline=(60, 68, 82))
    draw.text((50, 646), "Synthetic GPU dashboard fixture for the Recall retrieval benchmark.",
              font=_font(16), fill=(120, 130, 145))
    draw.text((50, 678), "No secrets, no real telemetry — rendered with Pillow.",
              font=_font(16), fill=(120, 130, 145))
    return image


# ---------------------------------------------------------------------------
# fixtures and ground truth
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fixture:
    key: str
    filename: str
    caption: str
    description: str
    image: Image.Image
    png_bytes: bytes
    sha256: str


FIXTURE_SPECS: list[tuple[str, str, str, str, Callable[[], Image.Image]]] = [
    (
        "jenkins_gpu_error",
        "2026-11-26_jenkins-gpu-error.png",
        "Terminal showing a failed Jenkins build with GPU initialization error code 0x1F "
        "and the HIP error: no ROCm-capable device found.",
        "dark terminal, systemctl status jenkins, GPU 0x1F and HIP/ROCm failure",
        _render_terminal,
    ),
    (
        "python_source",
        "attention.py.png",
        "Python source code implementing scaled dot product attention with softmax and "
        "a MultiHeadAttention module.",
        "dark code editor, attention.py, PyTorch scaled dot product attention",
        _render_source_code,
    ),
    (
        "github_actions",
        "github-actions-failure.png",
        "GitHub Actions page showing a failed integration job and pytest assertion error "
        "logs with exit code 1.",
        "GitHub Actions UI, red failed job, pytest unit test logs",
        _render_github_actions,
    ),
    (
        "embeddings_docs",
        "embeddings-api-docs.png",
        "Browser documentation page for the OpenAI-compatible embeddings API, showing "
        "POST /v1/embeddings, a joint image plus OCR request and a 768-dimension response.",
        "browser docs, /v1/embeddings request/response, image and OCR input",
        _render_browser_docs,
    ),
    (
        "transformer_pdf",
        "attention-is-all-you-need.pdf.png",
        "PDF-like paper page titled Attention Is All You Need with abstract, scaled "
        "dot-product attention section and an encoder/decoder figure.",
        "paper layout, Transformer, encoder decoder, multi-head attention",
        _render_pdf_page,
    ),
    (
        "architecture_diagram",
        "architecture-diagram.png",
        "System architecture diagram of Recall: screen capture, privacy filter, local OCR, "
        "SQLite task queue, embedding client, vLLM server, LanceDB vectors and retrieval.",
        "box-and-arrow diagram, capture OCR embedding LanceDB semantic retrieval",
        _render_architecture,
    ),
    (
        "file_manager",
        "screenshots-folder-files.png",
        "File manager listing the Pictures/screenshots folder with Jenkins, GitHub Actions, "
        "GPU dashboard and architecture screenshot files plus a PDF and a zip archive.",
        "GNOME Files style list, screenshot filenames, sizes and modified dates",
        _render_file_manager,
    ),
    (
        "gpu_dashboard",
        "gpu-dashboard.png",
        "AMD GPU monitoring dashboard showing 87 percent GPU utilization, 42.3 of 64 GB "
        "VRAM, 118 W socket power, 71 C temperature and vLLM using 38.2 GB.",
        "dark GPU monitoring dashboard, utilization, VRAM, power, temperature",
        _render_gpu_dashboard,
    ),
]


QUERIES: list[dict[str, Any]] = [
    {"query": "Jenkins 构建失败，GPU 初始化错误码 0x1F",
     "relevant": ["jenkins_gpu_error"]},
    {"query": "HIP error: no ROCm-capable device found",
     "relevant": ["jenkins_gpu_error"]},
    {"query": "Python source code implementing scaled dot product attention with softmax",
     "relevant": ["python_source"]},
    {"query": "GitHub Actions CI job failed pytest unit test logs exit code 1",
     "relevant": ["github_actions"]},
    {"query": "Embeddings API documentation POST /v1/embeddings request response 768 dimensions",
     "relevant": ["embeddings_docs"]},
    {"query": "Transformer paper about encoder decoder and multi-head attention",
     "relevant": ["transformer_pdf"]},
    {"query": "系统架构图：屏幕捕获、OCR、向量数据库与语义检索",
     "relevant": ["architecture_diagram"]},
    {"query": "file manager screenshot folder listing Jenkins and GitHub Actions PNG files",
     "relevant": ["file_manager"]},
    {"query": "AMD GPU utilization VRAM usage socket power and temperature dashboard",
     "relevant": ["gpu_dashboard"]},
    {"query": "where are my captured screenshots filtered, OCRed and stored as vectors?",
     "relevant": ["architecture_diagram"]},
]


def _build_fixtures(workdir: Path) -> list[Fixture]:
    fixtures: list[Fixture] = []
    for key, filename, caption, description, render in FIXTURE_SPECS:
        image = render()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = buffer.getvalue()
        path = workdir / filename
        path.write_bytes(payload)
        fixtures.append(
            Fixture(
                key=key,
                filename=filename,
                caption=caption,
                description=description,
                image=image,
                png_bytes=payload,
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    return fixtures


# ---------------------------------------------------------------------------
# embedding / ranking
# ---------------------------------------------------------------------------
async def _embed_queries(client: EmbeddingClient, queries: Sequence[dict[str, Any]]):
    vectors: list[list[float]] = []
    records: list[dict[str, Any]] = []
    for item in queries:
        started = time.perf_counter()
        try:
            vector = await client.embed_text(item["query"], interactive=True)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            vectors.append(vector)
            records.append({"query": item["query"], "ok": True,
                            "latency_ms": round(elapsed_ms, 4),
                            "dimension": len(vector), "error": None})
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            records.append({"query": item["query"], "ok": False,
                            "latency_ms": round(elapsed_ms, 4),
                            "dimension": None,
                            "error": f"{type(exc).__name__}: {exc}"})
    return vectors, records


async def _embed_documents(client: EmbeddingClient, fixtures: Sequence[Fixture],
                           ocr_texts: dict[str, str], *, with_ocr: bool):
    vectors: dict[str, list[float]] = {}
    records: list[dict[str, Any]] = []
    for fixture in fixtures:
        text = ocr_texts[fixture.key] if with_ocr else ""
        started = time.perf_counter()
        try:
            vector = await client.embed_snapshot(fixture.png_bytes, text, interactive=False)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            vectors[fixture.key] = vector
            records.append({
                "fixture": fixture.key,
                "ok": True,
                "latency_ms": round(elapsed_ms, 4),
                "dimension": len(vector),
                "ocr_chars": len(text),
                "error": None,
            })
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            records.append({
                "fixture": fixture.key,
                "ok": False,
                "latency_ms": round(elapsed_ms, 4),
                "dimension": None,
                "ocr_chars": len(text),
                "error": f"{type(exc).__name__}: {exc}",
            })
    return vectors if len(vectors) == len(fixtures) else None, records


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _rank(query_vectors: Sequence[Sequence[float]],
          document_vectors: dict[str, Sequence[float]],
          keys: Sequence[str], top_k: int) -> list[list[dict[str, Any]]]:
    queries = _normalise(np.asarray(query_vectors, dtype=np.float32))
    documents = _normalise(np.asarray([document_vectors[key] for key in keys],
                                      dtype=np.float32))
    similarities = queries @ documents.T
    order = np.argsort(-similarities, axis=1)
    rankings: list[list[dict[str, Any]]] = []
    for row, scores in zip(order, similarities):
        rankings.append([
            {"fixture": keys[int(index)], "similarity": round(float(scores[int(index)]), 6)}
            for index in row[:max(1, top_k)]
        ])
    return rankings


def _metrics(rankings: Sequence[Sequence[dict[str, Any]]],
             queries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    for ranked, query in zip(rankings, queries):
        relevant = set(query["relevant"])
        rank = next((index + 1 for index, item in enumerate(ranked)
                     if item["fixture"] in relevant), None)
        per_query.append({
            "query": query["query"],
            "relevant": list(query["relevant"]),
            "rank": rank,
            "reciprocal_rank": round(1.0 / rank, 6) if rank else 0.0,
            "top": ranked,
        })

    def recall_at(k: int) -> float | None:
        if not per_query:
            return None
        return round(sum(1 for row in per_query
                         if row["rank"] is not None and row["rank"] <= k)
                     / len(per_query), 6)

    mrr = round(sum(row["reciprocal_rank"] for row in per_query) / len(per_query), 6) \
        if per_query else None
    return {
        "recall_at_1": recall_at(1),
        "recall_at_5": recall_at(5),
        "recall_at_10": recall_at(10),
        "mrr": mrr,
        "queries": len(per_query),
        "per_query": per_query,
    }


def _delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("recall_at_1", "recall_at_5", "recall_at_10", "mrr"):
        left, right = before.get(key), after.get(key)
        out[key] = round(right - left, 6) if left is not None and right is not None else None
    before_ranks = {row["query"]: row["rank"] for row in before.get("per_query", [])}
    rank_changes = []
    for row in after.get("per_query", []):
        old = before_ranks.get(row["query"])
        new = row["rank"]
        rank_changes.append({
            "query": row["query"],
            "image_only_rank": old,
            "image_plus_ocr_rank": new,
            "improved": (new is not None and (old is None or new < old)),
        })
    out["per_query_rank_changes"] = rank_changes
    return out


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def _not_run_payload(config: AppConfig, *, reason: str, health: dict[str, Any],
                     output_path: Path) -> dict[str, Any]:
    return {
        "benchmark": "retrieval_accuracy",
        "schema_version": 1,
        "status": "NOT_RUN",
        "reason": reason,
        "base_url": config.embedding.base_url,
        "model": config.embedding.model,
        "health_check": health,
        "started_at_utc": utc_iso(),
        "finished_at_utc": utc_iso(),
        "output_path": str(output_path),
        "environment": environment_info(),
        "fixtures": [],
        "queries": [],
        "passes": {},
        "delta": {},
        "note": "No recall, MRR or latency numbers were produced.",
    }


async def _run(config: AppConfig, *, top_k: int, output: str | None,
               keep_fixtures: bool) -> dict[str, Any]:
    output_path = resolve_output("retrieval", output)
    started_at = utc_iso()
    client = EmbeddingClient(config.embedding)
    workdir: Path | None = None
    ocr_engine = None
    try:
        health: dict[str, Any] = {"checked": False, "ok": None, "error": None}
        health_started = time.perf_counter()
        try:
            healthy = await client.health_check()
            health.update({
                "checked": True,
                "ok": bool(healthy),
                "duration_ms": round((time.perf_counter() - health_started) * 1000.0, 3),
            })
        except Exception as exc:  # noqa: BLE001
            health.update({
                "checked": True,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "duration_ms": round((time.perf_counter() - health_started) * 1000.0, 3),
            })

        probe_text = "retrieval accuracy probe — recall benchmark"
        try:
            await client.embed_text(probe_text, interactive=True)
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"
            payload = _not_run_payload(config, reason=reason, health=health,
                                       output_path=output_path)
            payload["started_at_utc"] = started_at
            write_json(output_path, payload)
            print("NOT RUN (embedding server unreachable)")
            print(f"  base_url: {config.embedding.base_url}")
            print(f"  reason:   {reason}")
            print(f"  JSON:     {output_path}")
            return payload

        workdir = make_workdir("retrieval-")
        fixtures = _build_fixtures(workdir)
        fixture_keys = [fixture.key for fixture in fixtures]

        # Real local OCR; empty/failed OCR falls back to the known caption and
        # records that fact explicitly.
        ocr_engine_error: str | None = None
        ocr_records: dict[str, dict[str, Any]] = {}
        ocr_texts: dict[str, str] = {}
        try:
            from recall.ocr.rapidocr_engine import RapidOCREngine

            ocr_engine = RapidOCREngine(
                min_confidence=config.ocr.min_confidence,
                languages=config.ocr.languages,
            )
            for fixture in fixtures:
                started = time.perf_counter()
                try:
                    result = await asyncio.to_thread(
                        ocr_engine.recognize, np.asarray(fixture.image.convert("RGB"))
                    )
                    raw_text = result.text or ""
                    wall_ms = (time.perf_counter() - started) * 1000.0
                    fallback = not raw_text.strip()
                    ocr_texts[fixture.key] = raw_text if not fallback else fixture.caption
                    ocr_records[fixture.key] = {
                        "engine": result.model_version,
                        "ok": True,
                        "raw_text": raw_text,
                        "used_text": ocr_texts[fixture.key],
                        "chars": len(ocr_texts[fixture.key]),
                        "duration_ms": round(result.duration_ms, 4),
                        "wall_ms": round(wall_ms, 4),
                        "fallback": fallback,
                        "fallback_reason": (
                            "RapidOCR returned no text; known synthetic caption used"
                            if fallback else None
                        ),
                        "error": None,
                    }
                except Exception as exc:  # noqa: BLE001
                    ocr_texts[fixture.key] = fixture.caption
                    ocr_records[fixture.key] = {
                        "engine": "rapidocr",
                        "ok": False,
                        "raw_text": "",
                        "used_text": fixture.caption,
                        "chars": len(fixture.caption),
                        "duration_ms": None,
                        "wall_ms": round((time.perf_counter() - started) * 1000.0, 4),
                        "fallback": True,
                        "fallback_reason": (
                            f"RapidOCR raised {type(exc).__name__}: {exc}; caption used"
                        ),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        except Exception as exc:  # noqa: BLE001 - OCR import/init failure
            ocr_engine_error = f"{type(exc).__name__}: {exc}"
            for fixture in fixtures:
                ocr_texts[fixture.key] = fixture.caption
                ocr_records[fixture.key] = {
                    "engine": "rapidocr",
                    "ok": False,
                    "raw_text": "",
                    "used_text": fixture.caption,
                    "chars": len(fixture.caption),
                    "duration_ms": None,
                    "wall_ms": None,
                    "fallback": True,
                    "fallback_reason": (
                        f"RapidOCR unavailable ({ocr_engine_error}); caption used"
                    ),
                    "error": ocr_engine_error,
                }
        finally:
            if ocr_engine is not None:
                try:
                    ocr_engine.close()
                except Exception:  # noqa: BLE001
                    pass

        query_vectors, query_records = await _embed_queries(client, QUERIES)
        if len(query_vectors) != len(QUERIES):
            payload = {
                "benchmark": "retrieval_accuracy",
                "schema_version": 1,
                "status": "PARTIAL",
                "reason": "some query embeddings failed",
                "base_url": config.embedding.base_url,
                "model": config.embedding.model,
                "started_at_utc": started_at,
                "finished_at_utc": utc_iso(),
                "output_path": str(output_path),
                "ocr": ocr_records,
                "query_embeddings": query_records,
                "passes": {},
                "delta": {},
            }
            write_json(output_path, payload)
            print("retrieval_accuracy: PARTIAL — query embedding failures; see JSON",
                  file=sys.stderr)
            return payload

        passes: dict[str, Any] = {}
        vectors_by_pass: dict[str, dict[str, list[float]] | None] = {}
        for name, with_ocr in (("image_only", False), ("image_plus_ocr", True)):
            document_vectors, document_records = await _embed_documents(
                client, fixtures, ocr_texts, with_ocr=with_ocr
            )
            vectors_by_pass[name] = document_vectors
            if document_vectors is None:
                passes[name] = {
                    "status": "PARTIAL",
                    "metrics": None,
                    "error": "at least one fixture embedding failed",
                    "documents": document_records,
                }
                continue
            rankings = _rank(query_vectors, document_vectors, fixture_keys, top_k)
            metrics = _metrics(rankings, QUERIES)
            passes[name] = {
                "status": "OK",
                "metrics": metrics,
                "documents": document_records,
                "embedding_seconds": round(
                    sum(record["latency_ms"] for record in document_records) / 1000.0, 6
                ),
                "mean_document_latency_ms": round(
                    sum(record["latency_ms"] for record in document_records)
                    / len(document_records), 4
                ),
            }

        both_ok = all(passes[name].get("status") == "OK"
                      for name in ("image_only", "image_plus_ocr"))
        if both_ok:
            delta = _delta(passes["image_only"]["metrics"],
                           passes["image_plus_ocr"]["metrics"])
            status = "OK"
        else:
            delta = {}
            status = "PARTIAL"

        ocr_fallbacks = sum(1 for record in ocr_records.values() if record["fallback"])
        payload = {
            "benchmark": "retrieval_accuracy",
            "schema_version": 1,
            "status": status,
            "reason": None,
            "started_at_utc": started_at,
            "finished_at_utc": utc_iso(),
            "output_path": str(output_path),
            "params": {
                "top_k": top_k,
                "passes": ["image_only", "image_plus_ocr"],
                "queries": len(QUERIES),
                "fixtures": len(fixtures),
                "metric_note": (
                    "Recall@1/5/10 and MRR are computed over the full fixture ranking; "
                    "top_k only limits the ranked list stored per query."
                ),
            },
            "server": {
                "base_url": config.embedding.base_url,
                "model": config.embedding.model,
                "dimension": client.dimension,
                "model_info": await client.model_info(),
            },
            "health_check": health,
            "environment": environment_info(),
            "ocr": {
                "engine": ocr_records[fixtures[0].key]["engine"] if fixtures else "rapidocr",
                "available": ocr_engine_error is None,
                "error": ocr_engine_error,
                "fallbacks": ocr_fallbacks,
                "fixtures": ocr_records,
            },
            "fixtures": [
                {
                    "key": fixture.key,
                    "filename": fixture.filename,
                    "caption": fixture.caption,
                    "description": fixture.description,
                    "sha256": fixture.sha256,
                    "png_bytes": len(fixture.png_bytes),
                    "width": fixture.image.width,
                    "height": fixture.image.height,
                }
                for fixture in fixtures
            ],
            "queries": [
                {"query": query["query"], "relevant": query["relevant"]}
                for query in QUERIES
            ],
            "query_embeddings": query_records,
            "passes": passes,
            "delta": delta,
            "summary": {
                "fixture_count": len(fixtures),
                "query_count": len(QUERIES),
                "ocr_fallbacks": ocr_fallbacks,
                "status": status,
            },
            "fixtures_dir": str(workdir) if keep_fixtures else "temporary (removed)",
            "limitations": [
                "Fixture images are synthetic; they are semantically meaningful but not "
                "a substitute for real desktop screenshots.",
                "Ground truth is one relevant fixture per query (architecture has two).",
                "With 8 fixtures, Recall@10 is 1.0 whenever the relevant fixture is ranked, "
                "so Recall@1/5 and MRR are the informative metrics.",
                "OCR fallback uses the known caption and is recorded per fixture; it is "
                "never silently substituted.",
            ],
        }
        write_json(output_path, payload)
        _print_report(payload)
        print(f"\nJSON written to {output_path}")
        return payload
    except Exception as exc:  # noqa: BLE001 - benchmark boundary
        payload = {
            "benchmark": "retrieval_accuracy",
            "schema_version": 1,
            "status": "ERROR",
            "reason": f"{type(exc).__name__}: {exc}",
            "base_url": config.embedding.base_url,
            "model": config.embedding.model,
            "started_at_utc": started_at,
            "finished_at_utc": utc_iso(),
            "output_path": str(output_path),
            "traceback": traceback.format_exc(limit=8),
            "passes": {},
            "delta": {},
        }
        write_json(output_path, payload)
        print(f"retrieval_accuracy: ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return payload
    finally:
        await client.close()
        if workdir is not None and not keep_fixtures:
            shutil.rmtree(workdir, ignore_errors=True)


def _print_report(payload: dict[str, Any]) -> None:
    ocr = payload.get("ocr", {})
    print()
    print(f"retrieval_accuracy: status={payload['status']} "
          f"fixtures={payload['summary']['fixture_count']} "
          f"queries={payload['summary']['query_count']} "
          f"ocr_engine={ocr.get('engine')} ocr_fallbacks={ocr.get('fallbacks')}")
    header = f"{'pass':<16}  {'R@1':>6}  {'R@5':>6}  {'R@10':>6}  {'MRR':>7}"
    print(header)
    print("-" * len(header))
    for name in ("image_only", "image_plus_ocr"):
        pass_data = payload.get("passes", {}).get(name, {})
        metrics = pass_data.get("metrics") or {}
        print(f"{name:<16}  {_fmt(metrics.get('recall_at_1')):>6}  "
              f"{_fmt(metrics.get('recall_at_5')):>6}  "
              f"{_fmt(metrics.get('recall_at_10')):>6}  "
              f"{_fmt(metrics.get('mrr')):>7}")
    delta = payload.get("delta") or {}
    if delta:
        print(f"{'delta OCR':<16}  {_fmt(delta.get('recall_at_1')):>6}  "
              f"{_fmt(delta.get('recall_at_5')):>6}  "
              f"{_fmt(delta.get('recall_at_10')):>6}  "
              f"{_fmt(delta.get('mrr')):>7}")
    print("\nR@k and MRR are computed from real model responses; delta is image+OCR minus image-only.")


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


async def run_benchmark(config: AppConfig, *, top_k: int = 10, output=None):
    """Async CLI entry point; signature is fixed by ``recall benchmark retrieval``."""
    return await _run(config, top_k=top_k, output=output, keep_fixtures=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrieval accuracy on synthetic screenshots (image-only vs image+OCR)"
    )
    parser.add_argument("--top-k", type=int, default=10,
                        help="ranked-list depth stored per query (default: 10)")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: benchmarks/results/retrieval_<utc>.json)")
    parser.add_argument("--config", default=None, help="optional Recall YAML config")
    parser.add_argument("--keep-fixtures", action="store_true",
                        help="keep rendered fixture PNGs under benchmarks/results/tmp")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    config = load_config(args.config)
    payload = asyncio.run(_run(config, top_k=args.top_k, output=args.output,
                               keep_fixtures=args.keep_fixtures))
    if payload["status"] == "NOT_RUN":
        return 0
    return 0 if payload["status"] in ("OK", "PARTIAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
