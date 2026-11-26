"""Local IPC over a Unix domain socket (JSON-lines request/response).

Security: the socket lives in a 0700 per-user runtime directory, is chmod 0600,
and every accepted connection is checked with SO_PEERCRED so only processes of
the same UID can talk to the daemon.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_LINE = 4 * 1024 * 1024
DEFAULT_TIMEOUT = 210.0


class IPCError(RuntimeError):
    pass


class IPCUnavailable(IPCError):
    pass


def _peer_uid(writer: asyncio.StreamWriter) -> int | None:
    sock = writer.get_extra_info("socket")
    if sock is None:
        return None
    if not hasattr(socket, "SO_PEERCRED"):  # pragma: no cover - non-Linux
        return None
    try:
        data = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        return int.from_bytes(data[4:8], "little", signed=True)
    except OSError:  # pragma: no cover
        return None


class IPCServer:
    def __init__(self, facade, path: Path, *, on_shutdown=None) -> None:
        self.facade = facade
        self.path = Path(path)
        self.on_shutdown = on_shutdown
        self._server: asyncio.AbstractServer | None = None
        self._handlers = {
            "status": self._status,
            "health": self._health,
            "search": self._search,
            "timeline": self._timeline,
            "applications": self._applications,
            "snapshot": self._snapshot,
            "delete": self._delete,
            "delete_range": self._delete_range,
            "pause": self._pause,
            "resume": self._resume,
            "capture_now": self._capture_now,
            "consent": self._consent,
            "embedding_test": self._embedding_test,
            "ocr_retry": self._ocr_retry,
            "storage_stats": self._storage_stats,
            "cleanup": self._cleanup,
            "index_stats": self._index_stats,
            "rebuild_index": self._rebuild_index,
            "shutdown": self._shutdown,
        }

    async def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.parent.chmod(0o700)
        except OSError:  # pragma: no cover
            pass
        if self.path.exists():
            self.path.unlink()
        self._server = await asyncio.start_unix_server(
            self._handle_client, path=str(self.path), limit=MAX_LINE
        )
        try:
            self.path.chmod(0o600)
        except OSError:  # pragma: no cover
            pass
        logger.info("IPC listening on %s", self.path)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        try:
            self.path.unlink()
        except OSError:
            pass

    async def _handle_client(self, reader: asyncio.StreamReader,
                             writer: asyncio.StreamWriter) -> None:
        try:
            uid = _peer_uid(writer)
            if uid is not None and uid != os.getuid():
                logger.warning("rejected IPC connection from uid %s", uid)
                return
            while True:
                line = await reader.readline()
                if not line:
                    return
                if len(line) > MAX_LINE:
                    return
                try:
                    request = json.loads(line)
                    response = await self._dispatch(request)
                except json.JSONDecodeError:
                    response = {"ok": False, "error": {"type": "bad_request",
                                                       "message": "invalid JSON"}}
                except Exception as exc:  # noqa: BLE001 - reported to client
                    logger.exception("IPC request failed")
                    response = {"ok": False,
                                "error": {"type": type(exc).__name__, "message": str(exc)}}
                writer.write((json.dumps(response) + "\n").encode())
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:  # pragma: no cover
                pass

    async def _dispatch(self, request: dict) -> dict:
        request_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}
        handler = self._handlers.get(method)
        if handler is None:
            return {"id": request_id, "ok": False,
                    "error": {"type": "unknown_method", "message": str(method)}}
        result = await handler(params)
        return {"id": request_id, "ok": True, "result": result}

    # -- handlers --------------------------------------------------------
    async def _status(self, params: dict) -> dict:
        return self.facade.status()

    async def _health(self, params: dict) -> dict:
        return {"ok": True}

    async def _search(self, params: dict) -> list[dict]:
        from recall.models.search import SearchFilters

        filters = SearchFilters(
            start_timestamp_ms=params.get("start_timestamp_ms"),
            end_timestamp_ms=params.get("end_timestamp_ms"),
            application=params.get("application"),
            screen_id=params.get("screen_id"),
        )
        results = await self.facade.search(
            params.get("query", ""), top_k=params.get("top_k"), filters=filters
        )
        return [r.to_dict() for r in results]

    async def _timeline(self, params: dict) -> list[dict]:
        snapshots = self.facade.timeline(
            params.get("start_ms"), params.get("end_ms"), params.get("application"),
            limit=int(params.get("limit", 200)), offset=int(params.get("offset", 0)),
        )
        return [_snapshot_dict(s) for s in snapshots]

    async def _applications(self, params: dict) -> list[str]:
        return self.facade.applications()

    async def _snapshot(self, params: dict) -> dict | None:
        snapshot = self.facade.get_snapshot(params.get("snapshot_id", ""))
        return _snapshot_dict(snapshot, include_blocks=True) if snapshot else None

    async def _delete(self, params: dict) -> dict:
        return {"deleted": self.facade.delete_snapshot(params.get("snapshot_id", ""))}

    async def _delete_range(self, params: dict) -> dict:
        return {"deleted": self.facade.delete_range(
            int(params["start_ms"]), int(params["end_ms"])
        )}

    async def _pause(self, params: dict) -> dict:
        self.facade.capture.pause("user")
        return {"paused": True}

    async def _resume(self, params: dict) -> dict:
        if not self.facade.consent_granted():
            return {"paused": True, "reason": "consent_required"}
        self.facade.capture.resume()
        return {"paused": False}

    async def _capture_now(self, params: dict) -> dict:
        count = await self.facade.capture.capture_now()
        return {"frames": count}

    async def _consent(self, params: dict) -> dict:
        granted = bool(params.get("granted"))
        if granted:
            self.facade.grant_consent()
            self.facade.capture.resume()
        else:
            self.facade.revoke_consent()
        return {"consent_granted": granted}

    async def _embedding_test(self, params: dict) -> dict:
        return await self.facade.test_embedding()

    async def _ocr_retry(self, params: dict) -> dict:
        return await self.facade.retry_failed_ocr(int(params.get("limit", 50)))

    async def _storage_stats(self, params: dict) -> dict:
        return self.facade.storage_stats()

    async def _cleanup(self, params: dict) -> dict:
        return self.facade.cleanup()

    async def _index_stats(self, params: dict) -> dict:
        return self.facade.index_stats()

    async def _rebuild_index(self, params: dict) -> dict:
        return await self.facade.rebuild_index()

    async def _shutdown(self, params: dict) -> dict:
        self.facade.capture.stop()
        if self.on_shutdown is not None:
            asyncio.get_running_loop().call_soon(self.on_shutdown)
        return {"stopping": True}


def _snapshot_dict(snapshot, *, include_blocks: bool = False) -> dict:
    data = {
        "id": snapshot.id,
        "timestamp_ms": snapshot.timestamp_ms,
        "screen_id": snapshot.screen_id,
        "application": snapshot.application,
        "window_title": snapshot.window_title,
        "image_path": snapshot.image_path,
        "thumbnail_path": snapshot.thumbnail_path,
        "ocr_text": snapshot.ocr_text,
        "ocr_status": snapshot.ocr_status,
        "embedding_status": snapshot.embedding_status,
        "status": str(snapshot.status),
        "width": snapshot.width,
        "height": snapshot.height,
        "canonical_snapshot_id": snapshot.canonical_snapshot_id,
    }
    if include_blocks:
        data["ocr_blocks"] = [b.to_dict() for b in snapshot.ocr_blocks]
    return data


class IPCClient:
    def __init__(self, path: Path, *, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.path = Path(path)
        self.timeout = timeout
        self._counter = 0

    async def call(self, method: str, params: dict | None = None) -> Any:
        self._counter += 1
        request = {"id": self._counter, "method": method, "params": params or {}}
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.path), limit=MAX_LINE),
                timeout=5.0,
            )
        except (OSError, asyncio.TimeoutError) as exc:
            raise IPCUnavailable(f"daemon not reachable at {self.path}") from exc
        try:
            writer.write((json.dumps(request) + "\n").encode())
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=self.timeout)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:  # pragma: no cover
                pass
        if not line:
            raise IPCUnavailable("daemon closed the connection")
        response = json.loads(line)
        if not response.get("ok"):
            error = response.get("error") or {}
            raise IPCError(f"{error.get('type', 'error')}: {error.get('message', '')}")
        return response.get("result")

    def call_sync(self, method: str, params: dict | None = None) -> Any:
        return asyncio.run(self.call(method, params))
