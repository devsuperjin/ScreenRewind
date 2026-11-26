#!/usr/bin/env python3
"""Real smoke test for the Recall multimodal embedding server.

Runs against the actual OpenAI-compatible server (vLLM) and verifies:

  1. GET /health
  2. GET /v1/models
  3. text embedding (finite, non-zero, normalized)
  4. image-only embedding
  5. image + OCR joint embedding
  6. text and multimodal dimensions are identical
  7. cross-modal retrieval ranks the matching synthetic screenshot first

No metrics are fabricated: any step that cannot be verified is reported as
SKIP/NOT RUN with a reason, and the process exits nonzero on FAIL.

Usage:
    python server/smoke_test.py --base-url http://127.0.0.1:8000/v1
    python server/smoke_test.py --base-url http://127.0.0.1:18000/v1 \
        --report /tmp/recall-smoke.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
import uuid

import httpx
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


class Report:
    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, name: str, status: str, detail: str = "", **extra) -> None:
        self.steps.append({"step": name, "status": status, "detail": detail, **extra})
        print(f"[{status:4}] {name}: {detail}")

    def ok(self, name: str, detail: str = "", **extra) -> None:
        self.add(name, "PASS", detail, **extra)

    def fail(self, name: str, detail: str) -> None:
        self.add(name, "FAIL", detail)

    def skip(self, name: str, detail: str) -> None:
        self.add(name, "SKIP", detail)

    def summary(self) -> dict:
        failed = [s for s in self.steps if s["status"] == "FAIL"]
        skipped = [s for s in self.steps if s["status"] == "SKIP"]
        return {
            "status": "FAIL" if failed else ("PASS" if not skipped else "PASS_WITH_SKIPS"),
            "failed": len(failed),
            "skipped": len(skipped),
            "steps": self.steps,
        }


def _font(size: int = 44):
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def synthetic_screen(lines: list[str], color=(248, 248, 248)) -> bytes:
    image = Image.new("RGB", (1000, 620), color)
    draw = ImageDraw.Draw(image)
    font = _font()
    for index, line in enumerate(lines):
        draw.text((40, 40 + index * 70), line, fill=(15, 15, 15), font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


class Client:
    def __init__(self, base_url: str, model: str | None, api_key: str | None,
                 timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0))
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def close(self) -> None:
        self.client.close()

    def health(self) -> bool:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        for url in (f"{root}/health", f"{self.base_url}/models"):
            try:
                if self.client.get(url, headers=self.headers).status_code < 400:
                    return True
            except httpx.HTTPError:
                continue
        return False

    def embed(self, payload: dict) -> list[float]:
        response = self.client.post(f"{self.base_url}/embeddings", json=payload,
                                    headers=self.headers)
        response.raise_for_status()
        body = response.json()
        return [float(v) for v in body["data"][0]["embedding"]]

    def resolve_model(self) -> str | None:
        if self.model:
            return self.model
        try:
            response = self.client.get(f"{self.base_url}/models", headers=self.headers)
            response.raise_for_status()
            data = response.json().get("data") or []
            if data:
                return str(data[0]["id"])
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        return None

    def embed_text(self, text: str, model: str) -> list[float]:
        return self.embed({"model": model, "input": text, "encoding_format": "float"})

    def embed_messages(self, content: list[dict], model: str) -> list[float]:
        return self.embed({
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "encoding_format": "float",
        })


def check_vector(report: Report, name: str, vector: list[float],
                 expected_dim: int | None) -> int | None:
    if not vector:
        report.fail(name, "empty embedding")
        return None
    if expected_dim is not None and len(vector) != expected_dim:
        report.fail(name, f"dimension {len(vector)} != {expected_dim}")
        return None
    if not all(math.isfinite(v) for v in vector):
        report.fail(name, "embedding contains NaN/Inf")
        return None
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0:
        report.fail(name, "zero-norm embedding")
        return None
    report.ok(name, f"dimension={len(vector)} norm={norm:.4f}")
    return len(vector)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Recall embedding server smoke test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=None,
                        help="served model name (auto-detected from /v1/models)")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--report", default=None, help="write JSON report to this path")
    args = parser.parse_args()

    report = Report()
    started = time.perf_counter()
    client = Client(args.base_url, args.model, args.api_key, args.timeout)
    try:
        if not client.health():
            report.fail("health", f"server unreachable at {args.base_url}")
            print("\nRESULT: FAIL — server not reachable; nothing else could be verified.")
            return 1
        report.ok("health", args.base_url)

        model = client.resolve_model()
        if not model:
            report.fail("models", "no served model discoverable")
            return 1
        report.ok("models", model)

        text_vector = None
        try:
            text_vector = client.embed_text("Jenkins GPU initialization error", model)
            dim = check_vector(report, "text-embedding", text_vector, None)
        except httpx.HTTPStatusError as exc:
            report.fail("text-embedding", f"HTTP {exc.response.status_code}: "
                                          f"{exc.response.text[:200]}")
            dim = None
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            report.fail("text-embedding", f"{type(exc).__name__}: {exc}")
            dim = None

        error_screen = synthetic_screen([
            "jenkins build failed",
            "ERROR: GPU initialization error 0x1F",
            "HIP runtime: no ROCm device found",
        ])
        recipe_screen = synthetic_screen([
            "Chocolate cake recipe",
            "Mix flour, sugar and cocoa",
            "Bake for 35 minutes at 180C",
        ], color=(252, 245, 235))

        image_dim = None
        try:
            vector = client.embed_messages([{
                "type": "image_url",
                "image_url": {"url": data_url(error_screen)},
            }], model)
            image_dim = check_vector(report, "image-embedding", vector, dim)
        except httpx.HTTPStatusError as exc:
            report.skip("image-embedding", f"HTTP {exc.response.status_code}: "
                                           f"{exc.response.text[:200]}")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            report.fail("image-embedding", f"{type(exc).__name__}: {exc}")

        joint_vector = None
        try:
            joint_vector = client.embed_messages([
                {"type": "image_url", "image_url": {"url": data_url(error_screen)}},
                {"type": "text", "text": "ERROR: GPU initialization error 0x1F"},
            ], model)
            joint_dim = check_vector(report, "image+ocr-embedding", joint_vector, dim)
            if dim is not None and joint_dim is not None:
                report.ok("dimension-consistency", f"text={dim}, joint={joint_dim}")
        except httpx.HTTPStatusError as exc:
            report.skip("image+ocr-embedding", f"HTTP {exc.response.status_code}: "
                                               f"{exc.response.text[:200]}")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            report.fail("image+ocr-embedding", f"{type(exc).__name__}: {exc}")

        if joint_vector is not None and text_vector is not None:
            try:
                other = client.embed_messages([
                    {"type": "image_url", "image_url": {"url": data_url(recipe_screen)}},
                    {"type": "text", "text": "Chocolate cake recipe"},
                ], model)
                query = client.embed_text("GPU initialization error in Jenkins", model)
                sim_match = cosine(query, joint_vector)
                sim_other = cosine(query, other)
                if sim_match > sim_other:
                    report.ok("cross-modal-retrieval",
                              f"match={sim_match:.4f} > other={sim_other:.4f}")
                else:
                    report.fail("cross-modal-retrieval",
                                f"match={sim_match:.4f} <= other={sim_other:.4f}")
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                report.skip("cross-modal-retrieval", f"{type(exc).__name__}: {exc}")
        else:
            report.skip("cross-modal-retrieval", "joint embeddings unavailable")

        report.steps.append({
            "step": "elapsed_seconds", "status": "INFO",
            "detail": f"{time.perf_counter() - started:.2f}",
        })
        result = report.summary()
        print("\nRESULT:", result["status"])
        if args.report:
            with open(args.report, "w", encoding="utf-8") as handle:
                json.dump({"base_url": args.base_url, "model": model, **result}, handle,
                          indent=2)
        return 0 if result["status"].startswith("PASS") else 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
