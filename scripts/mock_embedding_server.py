#!/usr/bin/env python3
"""Development-only mock of the embedding server (NO GPU, NOT a benchmark).

Useful for UI demos, integration verification and offline development:

    uv run python scripts/mock_embedding_server.py --port 18000

It implements `GET /health`, `GET /v1/models` and `POST /v1/embeddings`
(text, and multimodal `messages` with image + OCR text), returning a
deterministic bag-of-words vector. It is NOT a semantic model: never use its
retrieval quality as evidence for the real model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIMENSION = 64
MODEL = "Qwen/Qwen3-VL-Embedding-2B"


def vector_for_text(text: str) -> list[float]:
    vector = [0.0] * DIMENSION
    for token in re.findall(r"[a-z0-9]+", (text or "").lower()):
        index = int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % DIMENSION
        vector[index] += 1.0
    vector[int(hashlib.md5(b"empty").hexdigest()[:8], 16) % DIMENSION] += 0.01
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector]


def text_from_payload(payload: dict) -> str:
    if "input" in payload:
        raw = payload["input"]
        return raw if isinstance(raw, str) else " ".join(map(str, raw))
    parts: list[str] = []
    for message in payload.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(item.get("text", "") for item in content if item.get("type") == "text")
    return "\n".join(parts)


class Handler(BaseHTTPRequestHandler):
    server_version = "RecallMockEmbedding/0.1"

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003 - stdlib signature
        print(f"[mock-embedding] {fmt % args}")

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            self._json(200, {"status": "ok", "mode": "mock"})
        elif self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/embeddings":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json(400, {"error": "invalid json"})
            return
        text = text_from_payload(payload)
        vector = vector_for_text(text or "image")
        self._json(200, {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": vector}],
            "model": payload.get("model", MODEL),
            "usage": {"prompt_tokens": len(text.split()), "total_tokens": len(text.split())},
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"mock embedding server on http://{args.host}:{args.port}/v1 "
          f"(dimension={DIMENSION}, NOT a real model)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
