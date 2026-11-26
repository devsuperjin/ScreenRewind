"""Pure vector retrieval: query -> same model -> cosine search -> snapshots."""

from __future__ import annotations

import logging

from recall.config import AppConfig
from recall.embedding.client import EmbeddingClient
from recall.models.search import SearchFilters, SearchResult
from recall.storage.metadata_store import MetadataStore
from recall.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Raised when a search cannot be executed."""


class RetrievalEngine:
    """The only search path: semantic vector search, no keyword/FTS fallback."""

    def __init__(self, client: EmbeddingClient, metadata: MetadataStore,
                 vector_store_factory, config: AppConfig) -> None:
        self.client = client
        self.metadata = metadata
        self.vector_store_factory = vector_store_factory
        self.config = config

    async def search(self, query: str, top_k: int = 20,
                     filters: SearchFilters | None = None) -> list[SearchResult]:
        query = query.strip()
        if not query:
            return []
        top_k = max(1, min(top_k, 200))
        vector = await self.client.embed_text(query, interactive=True)
        dimension = self.client.dimension
        assert dimension is not None
        fingerprint = self.client.fingerprint()
        store: VectorStore = self.vector_store_factory(fingerprint, dimension)
        if not store.exists():
            return []
        hits = store.search(vector, top_k=top_k * 2, filters=filters)
        if not hits:
            return []
        snapshots = self.metadata.get_many([hit.snapshot_id for hit in hits])
        results: list[SearchResult] = []
        for hit in hits:
            snapshot = snapshots.get(hit.snapshot_id)
            if snapshot is None:
                continue
            results.append(
                SearchResult(
                    snapshot_id=snapshot.id,
                    similarity=hit.similarity,
                    distance=hit.distance,
                    timestamp_ms=snapshot.timestamp_ms,
                    application=snapshot.application,
                    image_path=snapshot.image_path,
                    thumbnail_path=snapshot.thumbnail_path,
                    ocr_text=snapshot.ocr_text,
                    screen_id=snapshot.screen_id,
                    window_title=snapshot.window_title,
                )
            )
            if len(results) >= top_k:
                break
        return results
