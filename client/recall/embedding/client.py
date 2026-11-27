"""Async client for the multimodal embedding server (OpenAI-compatible API)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from recall.config import EmbeddingConfig
from recall.embedding.preprocessing import PreparedImage, prepare_image
from recall.embedding.protocol import (
    EmbeddingResponse,
    parse_response,
    snapshot_payload,
    text_payload,
)
from recall.models.embedding import (
    EmbeddingFingerprint,
    EmbeddingValidationError,
    l2_normalize,
)

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """Base class for embedding failures."""


class EmbeddingUnavailable(EmbeddingError):
    """Server unreachable / timed out. Task stays pending and is retried."""

    retryable = True


class EmbeddingRateLimited(EmbeddingError):
    retryable = True

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class EmbeddingRequestRejected(EmbeddingError):
    """Fatal request error (bad payload, auth, wrong model, dimension mismatch)."""

    retryable = False


class EmbeddingDimensionMismatch(EmbeddingError):
    """The server returned a vector whose dimension differs from the index."""

    retryable = False


def classify_status(status: int, retry_after: str | None = None) -> EmbeddingError:
    if status == 429:
        delay: float | None = None
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        return EmbeddingRateLimited(f"HTTP 429 rate limited", retry_after=delay)
    if status in RETRYABLE_STATUS:
        return EmbeddingUnavailable(f"HTTP {status} from embedding server")
    return EmbeddingRequestRejected(f"HTTP {status} from embedding server: request rejected")


class EmbeddingClient:
    """Single-model embedding client.

    The server is stateless: text queries and (image + OCR) snapshots are sent
    to the same ``/v1/embeddings`` endpoint.
    """

    def __init__(self, config: EmbeddingConfig, *, transport: httpx.AsyncBaseTransport | None = None,
                 client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self._dimension: int | None = None
        self._transport = transport
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
            transport=transport,
            verify=config.verify_tls,
        )
        self._background_gate = asyncio.Semaphore(config.concurrency)
        self._interactive_gate = asyncio.Semaphore(max(1, config.concurrency))

    # -- plumbing --------------------------------------------------------
    @property
    def dimension(self) -> int | None:
        return self._dimension

    def fingerprint(self, *, model_revision: str | None = None) -> EmbeddingFingerprint:
        if self._dimension is None:
            raise EmbeddingError("embedding dimension not established yet")
        return EmbeddingFingerprint(
            model_id=self.config.model,
            model_revision=model_revision or self.config.model_revision,
            dimension=self._dimension,
            normalization="l2" if self.config.normalize else "none",
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self.config.api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def _post(self, payload: dict, *, interactive: bool,
                    _attempt: int = 0) -> EmbeddingResponse:
        gate = self._interactive_gate if interactive else self._background_gate
        async with gate:
            started = time.perf_counter()
            try:
                response = await self._client.post(
                    f"{self.base_url}/embeddings", json=payload, headers=self._headers()
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout,
                    httpx.WriteTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError,
                    httpx.ReadError, httpx.WriteError) as exc:
                # A suspended laptop leaves stale keep-alive sockets behind; retry
                # once with a fresh connection before reporting the server down.
                if self._owns_client and self._transport is None and _attempt == 0:
                    logger.info("embedding transport error (%s); reconnecting",
                                type(exc).__name__)
                    await self._recreate_http_client()
                    return await self._post(payload, interactive=interactive, _attempt=1)
                raise EmbeddingUnavailable(f"embedding server unreachable: {type(exc).__name__}") from exc
            except httpx.HTTPError as exc:  # pragma: no cover - unusual transport errors
                raise EmbeddingUnavailable(f"transport error: {type(exc).__name__}") from exc
            if response.status_code >= 400:
                raise classify_status(response.status_code, response.headers.get("retry-after"))
            try:
                body = response.json()
            except ValueError as exc:
                raise EmbeddingRequestRejected("embedding server returned non-JSON body") from exc
            result = parse_response(
                body,
                expected_dimension=self._dimension,
                payload_bytes=len(response.content),
            )
            if self.config.normalize:
                result = EmbeddingResponse(
                    vector=l2_normalize(result.vector),
                    model=result.model or self.config.model,
                    payload_bytes=result.payload_bytes,
                )
            if self._dimension is None:
                self._dimension = len(result.vector)
            logger.debug(
                "embedding ok in %.0f ms (%d dims, %d bytes payload)",
                (time.perf_counter() - started) * 1000,
                len(result.vector),
                len(response.request.content or b""),
            )
            return result

    async def _recreate_http_client(self) -> None:
        try:
            await self._client.aclose()
        except Exception:  # pragma: no cover - already closed
            pass
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=10.0),
            verify=self.config.verify_tls,
        )

    # -- API -------------------------------------------------------------
    async def embed_text(self, text: str, *, interactive: bool = True) -> list[float]:
        if not text.strip():
            raise EmbeddingRequestRejected("query text is empty")
        payload = text_payload(self.config.model, text)
        return (await self._post(payload, interactive=interactive)).vector

    async def embed_snapshot(self, image: bytes, ocr_text: str, *,
                             interactive: bool = False) -> list[float]:
        prepared = prepare_image(image, self.config.max_image_pixels)
        return await self.embed_prepared(prepared, ocr_text, interactive=interactive)

    async def embed_prepared(self, prepared: PreparedImage, ocr_text: str, *,
                             interactive: bool = False) -> list[float]:
        """Embed an already prepared image and return the joint vector."""
        payload = snapshot_payload(self.config.model, prepared.jpeg_bytes, ocr_text)
        return (await self._post(payload, interactive=interactive)).vector

    async def probe_dimension(self) -> int:
        if self._dimension is None:
            await self.embed_text("dimension probe", interactive=True)
        assert self._dimension is not None
        return self._dimension

    async def health_check(self) -> bool:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        for url in (f"{root}/health", f"{self.base_url}/models"):
            try:
                response = await self._client.get(url, headers=self._headers(), timeout=5.0)
            except httpx.HTTPError:
                continue
            if response.status_code < 400:
                return True
        return False

    async def model_info(self) -> dict[str, Any] | None:
        try:
            response = await self._client.get(
                f"{self.base_url}/models", headers=self._headers(), timeout=10.0
            )
        except httpx.HTTPError:
            return None
        if response.status_code >= 400:
            return None
        try:
            return response.json()
        except ValueError:
            return None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "EmbeddingClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
