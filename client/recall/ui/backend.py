"""UI-facing data access: daemon over IPC when available, local facade otherwise.

All methods are coroutines meant to be submitted through
:class:`recall.ui.async_bridge.AsyncBridge`; none of them may be called on the
Qt main thread.  Only read operations fall back to the local facade when the
background service is offline.  Mutating operations (delete, consent, capture
control) deliberately require the daemon so the UI never edits the database
behind a running service's back.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recall.config import AppConfig
from recall.models.search import SearchFilters
from recall.utils.paths import socket_path

logger = logging.getLogger(__name__)


class ServiceOfflineError(RuntimeError):
    """Raised when an operation requires the background daemon but it is offline."""


class BackendUnavailableError(RuntimeError):
    """Raised when neither the daemon nor the local facade can serve the UI."""


@dataclass(frozen=True)
class OcrBlockInfo:
    text: str
    confidence: float
    bbox: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class SnapshotInfo:
    id: str
    timestamp_ms: int
    application: str | None
    window_title: str | None
    image_path: str
    thumbnail_path: str | None
    ocr_text: str
    ocr_status: str
    embedding_status: str
    status: str
    screen_id: str
    width: int
    height: int
    ocr_blocks: tuple[OcrBlockInfo, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SearchHit:
    snapshot_id: str
    similarity: float
    timestamp_ms: int
    application: str | None
    window_title: str | None
    image_path: str
    thumbnail_path: str | None
    ocr_text: str
    screen_id: str


@dataclass(frozen=True)
class EmbeddingReport:
    healthy: bool
    base_url: str
    model: str
    dimension: int | None = None
    error: str | None = None


def _value(raw: Any, key: str, default: Any = None) -> Any:
    if isinstance(raw, dict):
        return raw.get(key, default)
    return getattr(raw, key, default)


def _block_info(raw: Any) -> OcrBlockInfo | None:
    if raw is None:
        return None
    text = str(_value(raw, "text", ""))
    try:
        confidence = float(_value(raw, "confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    points: list[tuple[float, float]] = []
    for point in _value(raw, "bbox", []) or []:
        try:
            points.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return OcrBlockInfo(text=text, confidence=confidence, bbox=tuple(points))


def _snapshot_info(raw: Any, *, include_blocks: bool = False) -> SnapshotInfo:
    blocks: tuple[OcrBlockInfo, ...] = ()
    if include_blocks:
        normalized = [
            block
            for block in (_block_info(item) for item in (_value(raw, "ocr_blocks", []) or []))
            if block is not None
        ]
        blocks = tuple(normalized)
    status = _value(raw, "status", "")
    try:
        status_text = str(status) if status is not None else ""
    except Exception:  # pragma: no cover - defensive
        status_text = ""
    return SnapshotInfo(
        id=str(_value(raw, "id") or _value(raw, "snapshot_id") or ""),
        timestamp_ms=int(_value(raw, "timestamp_ms", 0) or 0),
        application=_value(raw, "application"),
        window_title=_value(raw, "window_title"),
        image_path=str(_value(raw, "image_path", "") or ""),
        thumbnail_path=_value(raw, "thumbnail_path"),
        ocr_text=str(_value(raw, "ocr_text", "") or ""),
        ocr_status=str(_value(raw, "ocr_status", "") or ""),
        embedding_status=str(_value(raw, "embedding_status", "") or ""),
        status=status_text,
        screen_id=str(_value(raw, "screen_id", "") or ""),
        width=int(_value(raw, "width", 0) or 0),
        height=int(_value(raw, "height", 0) or 0),
        ocr_blocks=blocks,
    )


def _search_hit(raw: Any) -> SearchHit:
    # ``similarity`` is already cosine similarity in 0..1.  Never use distance.
    try:
        similarity = float(_value(raw, "similarity", 0.0) or 0.0)
    except (TypeError, ValueError):
        similarity = 0.0
    return SearchHit(
        snapshot_id=str(_value(raw, "snapshot_id", "") or ""),
        similarity=similarity,
        timestamp_ms=int(_value(raw, "timestamp_ms", 0) or 0),
        application=_value(raw, "application"),
        window_title=_value(raw, "window_title"),
        image_path=str(_value(raw, "image_path", "") or ""),
        thumbnail_path=_value(raw, "thumbnail_path"),
        ocr_text=str(_value(raw, "ocr_text", "") or ""),
        screen_id=str(_value(raw, "screen_id", "") or ""),
    )


class Backend:
    """Routes UI reads/writes to IPC or a local :class:`Recall` facade."""

    def __init__(self, config: AppConfig, config_path: str | None = None) -> None:
        self.config = config
        self.config_path = config_path
        self.data_root: Path = Path(config.data_path())
        self._facade: Any = None
        self._ipc: Any = None
        self._mode: str | None = None

    # -- state -----------------------------------------------------------
    @property
    def mode(self) -> str | None:
        return self._mode

    @property
    def write_allowed(self) -> bool:
        return self._mode == "daemon"

    def resolve_image(self, relative_path: str | None) -> Path | None:
        if not relative_path:
            return None
        path = Path(relative_path)
        if path.is_absolute():
            return path
        return self.data_root / path

    # -- connection ------------------------------------------------------
    async def initialize(self) -> dict:
        await self.refresh_mode()
        return await self.status()

    async def refresh_mode(self) -> str:
        if await self._probe_daemon():
            if self._mode != "daemon":
                await self._close_facade()
                self._mode = "daemon"
                logger.info("UI connected to background service")
        else:
            if self._mode != "direct":
                self._mode = "direct"
                logger.info("background service offline; UI uses local read-only facade")
            await self._ensure_facade()
        return self._mode

    async def _probe_daemon(self) -> bool:
        path = socket_path()
        if not path.exists():
            return False
        from recall.service.ipc import IPCClient, IPCError

        if self._ipc is None or self._ipc.path != path:
            self._ipc = IPCClient(path, timeout=180.0)
        try:
            await asyncio.wait_for(self._ipc.call("health"), timeout=8.0)
        except (IPCError, OSError, asyncio.TimeoutError) as exc:
            logger.info("background service not reachable: %s", exc)
            return False
        return True

    async def _ensure_facade(self) -> Any:
        if self._facade is None:
            from recall.service.facade import Recall

            self._facade = Recall(self.config)
            logger.info("UI opened local facade at %s", self._facade.data_path)
        return self._facade

    async def _close_facade(self) -> None:
        facade = self._facade
        self._facade = None
        if facade is not None:
            try:
                await facade.aclose()
            except Exception:  # pragma: no cover - close must not crash exit
                logger.exception("closing the local facade failed")

    async def aclose(self) -> None:
        await self._close_facade()

    # -- status ----------------------------------------------------------
    async def status(self, *, _allow_reconnect: bool = True) -> dict:
        if self._mode is None:
            await self.refresh_mode()
        # The daemon can be restarted while the UI stays open; do not stay in
        # read-only mode forever just because it was offline at startup.
        if _allow_reconnect and self._mode == "direct" and await self._probe_daemon():
            await self._close_facade()
            self._mode = "daemon"
            logger.info("background service is back; UI reconnected")
        if self._mode == "daemon":
            from recall.service.ipc import IPCError

            try:
                payload = await self._ipc.call("status")
            except (IPCError, OSError, asyncio.TimeoutError) as exc:
                if await self._probe_daemon():
                    raise BackendUnavailableError(f"service status failed: {exc}") from exc
                logger.warning("background service disappeared: %s", exc)
                await self.refresh_mode()
                return await self.status(_allow_reconnect=False)
            result = dict(payload or {})
            result["mode"] = "daemon"
            result["service_running"] = True
            data_dir = result.get("data_dir")
            if data_dir:
                self.data_root = Path(str(data_dir))
            return result

        facade = await self._ensure_facade()
        payload = await asyncio.to_thread(facade.status)
        result = dict(payload or {})
        result["mode"] = "direct"
        result["service_running"] = False
        result["running"] = False
        data_dir = result.get("data_dir")
        if data_dir:
            self.data_root = Path(str(data_dir))
        return result

    # -- read operations -------------------------------------------------
    async def search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        if self._mode is None:
            await self.refresh_mode()
        filters = filters or SearchFilters()
        if self._mode == "daemon":
            from recall.service.ipc import IPCError, IPCUnavailable

            params = {
                "query": query,
                "top_k": top_k,
                "start_timestamp_ms": filters.start_timestamp_ms,
                "end_timestamp_ms": filters.end_timestamp_ms,
                "application": filters.application,
                "screen_id": filters.screen_id,
            }
            try:
                rows = await self._ipc.call("search", params)
            except IPCUnavailable as exc:
                raise ServiceOfflineError(
                    "The background service stopped while searching."
                ) from exc
            except IPCError:
                raise
            return [_search_hit(row) for row in (rows or [])]

        facade = await self._ensure_facade()
        results = await facade.search(query, top_k=top_k, filters=filters)
        return [_search_hit(result) for result in results]

    async def timeline(
        self,
        start_ms: int,
        end_ms: int,
        application: str | None = None,
        *,
        limit: int = 1000,
    ) -> list[SnapshotInfo]:
        if self._mode is None:
            await self.refresh_mode()
        if self._mode == "daemon":
            from recall.service.ipc import IPCUnavailable

            try:
                rows = await self._ipc.call(
                    "timeline",
                    {
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "application": application,
                        "limit": limit,
                        "offset": 0,
                    },
                )
            except IPCUnavailable as exc:
                raise ServiceOfflineError(
                    "The background service stopped while loading the timeline."
                ) from exc
            return [_snapshot_info(row) for row in (rows or [])]

        facade = await self._ensure_facade()
        snapshots = await asyncio.to_thread(
            facade.timeline, start_ms, end_ms, application, limit, 0
        )
        return [_snapshot_info(snapshot) for snapshot in snapshots]

    async def applications(self) -> list[str]:
        if self._mode is None:
            await self.refresh_mode()
        if self._mode == "daemon":
            from recall.service.ipc import IPCUnavailable

            try:
                rows = await self._ipc.call("applications")
            except IPCUnavailable as exc:
                raise ServiceOfflineError("The background service is not running.") from exc
            return [str(name) for name in (rows or []) if name]

        facade = await self._ensure_facade()
        names = await asyncio.to_thread(facade.applications)
        return [str(name) for name in names if name]

    async def get_snapshot(self, snapshot_id: str) -> SnapshotInfo | None:
        if self._mode is None:
            await self.refresh_mode()
        if self._mode == "daemon":
            from recall.service.ipc import IPCUnavailable

            try:
                row = await self._ipc.call("snapshot", {"snapshot_id": snapshot_id})
            except IPCUnavailable as exc:
                raise ServiceOfflineError("The background service is not running.") from exc
            return _snapshot_info(row, include_blocks=True) if row else None

        facade = await self._ensure_facade()
        snapshot = await asyncio.to_thread(facade.get_snapshot, snapshot_id)
        return _snapshot_info(snapshot, include_blocks=True) if snapshot else None

    # -- write operations (daemon only) ----------------------------------
    async def delete_snapshot(self, snapshot_id: str) -> bool:
        self._require_daemon("delete snapshots")
        from recall.service.ipc import IPCUnavailable

        try:
            result = await self._ipc.call("delete", {"snapshot_id": snapshot_id})
        except IPCUnavailable as exc:
            raise ServiceOfflineError("The background service is not running.") from exc
        return bool((result or {}).get("deleted"))

    def _require_daemon(self, action: str) -> None:
        if not self.write_allowed:
            raise ServiceOfflineError(
                f"The background service must be running to {action}."
            )

    async def set_consent(self, granted: bool) -> bool:
        self._require_daemon("change consent")
        from recall.service.ipc import IPCUnavailable

        try:
            result = await self._ipc.call("consent", {"granted": bool(granted)})
        except IPCUnavailable as exc:
            raise ServiceOfflineError("The background service is not running.") from exc
        return bool((result or {}).get("consent_granted"))

    async def consent_granted(self) -> bool:
        if self._mode == "daemon":
            payload = await self.status()
            return bool(payload.get("consent_granted"))
        facade = await self._ensure_facade()
        return bool(await asyncio.to_thread(facade.consent_granted))

    async def pause_capture(self) -> dict:
        self._require_daemon("pause capture")
        return await self._call_daemon("pause")

    async def resume_capture(self) -> dict:
        self._require_daemon("resume capture")
        return await self._call_daemon("resume")

    async def capture_now(self) -> int:
        self._require_daemon("capture the screen")
        result = await self._call_daemon("capture_now")
        return int((result or {}).get("frames", 0))

    async def _call_daemon(self, method: str) -> dict:
        from recall.service.ipc import IPCUnavailable

        try:
            result = await self._ipc.call(method)
        except IPCUnavailable as exc:
            raise ServiceOfflineError("The background service is not running.") from exc
        return dict(result or {})

    # -- embedding -------------------------------------------------------
    async def test_embedding(self) -> EmbeddingReport:
        if self._mode is None:
            await self.refresh_mode()
        if self._mode == "daemon":
            from recall.service.ipc import IPCUnavailable

            try:
                raw = await self._ipc.call("embedding_test")
            except IPCUnavailable as exc:
                raise ServiceOfflineError("The background service is not running.") from exc
            payload = dict(raw or {})
            return EmbeddingReport(
                healthy=bool(payload.get("healthy")),
                base_url=str(payload.get("base_url", self.config.embedding.base_url)),
                model=str(payload.get("model", self.config.embedding.model)),
                dimension=payload.get("dimension"),
                error=payload.get("error"),
            )

        facade = await self._ensure_facade()
        payload = dict(await facade.test_embedding() or {})
        return EmbeddingReport(
            healthy=bool(payload.get("healthy")),
            base_url=str(payload.get("base_url", self.config.embedding.base_url)),
            model=str(payload.get("model", self.config.embedding.model)),
            dimension=payload.get("dimension"),
            error=payload.get("error"),
        )

    async def embedding_health(self) -> bool:
        if self._mode == "daemon":
            report = await self.test_embedding()
            return report.healthy
        facade = await self._ensure_facade()
        return bool(await facade.client.health_check())

    # -- lifecycle -------------------------------------------------------
    async def start_service(self) -> dict:
        from recall.service.lifecycle import start

        result = await asyncio.to_thread(start, config_path=self.config_path)
        # Refresh even when the start call timed out: the daemon may have come
        # up just after the timeout and the UI should notice it.
        await self.refresh_mode()
        return dict(result or {})

    async def stop_service(self) -> dict:
        from recall.service.lifecycle import stop

        result = await asyncio.to_thread(stop)
        await self.refresh_mode()
        return dict(result or {})
