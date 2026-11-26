"""LanceDB vector store: one table per embedding fingerprint, cosine distance."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from recall.models.search import SearchFilters

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorHit:
    snapshot_id: str
    distance: float
    timestamp_ms: int
    application: str | None
    screen_id: str

    @property
    def similarity(self) -> float:
        """LanceDB cosine distance -> cosine similarity (distance = 1 - similarity)."""
        return 1.0 - self.distance


@dataclass(frozen=True)
class VectorIndexStats:
    index_name: str
    rows: int
    size_bytes: int
    has_ann_index: bool


class VectorStore:
    """Thin wrapper over embedded LanceDB.

    Each embedding fingerprint gets its own table so vectors from different
    models/templates can never be mixed, even when dimensions match.
    """

    def __init__(self, root: Path, dimension: int, *, fingerprint: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self.fingerprint = fingerprint
        self.table_name = f"vectors_{fingerprint}"
        self._db = None
        self._table = None

    # -- connection ------------------------------------------------------
    @property
    def db(self):
        if self._db is None:
            import lancedb

            self._db = lancedb.connect(str(self.root))
        return self._db

    def _table_names(self) -> list[str]:
        try:
            names = self.db.list_tables()
        except AttributeError:  # pragma: no cover - older lancedb
            names = self.db.table_names()
        if hasattr(names, "tables"):
            names = names.tables
        if isinstance(names, list):
            return [str(n) for n in names]
        return [str(n) for n in list(names)]  # pragma: no cover - paginated variants

    def _latest(self):
        """Re-checkout the newest table version so readers never see stale data."""
        table = self.open(create=False)
        if table is None:
            return None
        try:
            table.checkout_latest()
        except Exception:  # pragma: no cover - older lancedb
            self._table = None
            table = self.open(create=False)
        return table

    def _schema(self) -> pa.Schema:
        return pa.schema([
            pa.field("snapshot_id", pa.string()),
            pa.field("timestamp_ms", pa.int64()),
            pa.field("application", pa.string()),
            pa.field("screen_id", pa.string()),
            pa.field("embedding_fingerprint", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), self.dimension)),
        ])

    def open(self, *, create: bool = True):
        if self._table is None:
            if self.table_name in self._table_names():
                self._table = self.db.open_table(self.table_name)
            elif create:
                self._table = self.db.create_table(
                    self.table_name, schema=self._schema(), exist_ok=True
                )
        return self._table

    @property
    def table(self):
        return self.open(create=True)

    def exists(self) -> bool:
        return self.table_name in self._table_names()

    # -- writes ----------------------------------------------------------
    def upsert(self, records: list[dict]) -> int:
        """Idempotent upsert keyed on snapshot_id."""
        if not records:
            return 0
        for record in records:
            vector = record["vector"]
            if len(vector) != self.dimension:
                raise ValueError(
                    f"vector dimension {len(vector)} != index dimension {self.dimension}"
                )
            record.setdefault("embedding_fingerprint", self.fingerprint)
        table = self.table
        table.merge_insert("snapshot_id").when_matched_update_all()\
            .when_not_matched_insert_all().execute(records)
        self._table = None
        return len(records)

    def delete(self, snapshot_ids: list[str]) -> int:
        if not snapshot_ids:
            return 0
        table = self._latest()
        if table is None:
            return 0
        quoted = ",".join("'" + sid.replace("'", "''") + "'" for sid in snapshot_ids)
        try:
            table.delete(f"snapshot_id IN ({quoted})")
        except Exception as exc:  # pragma: no cover - backend specific
            logger.warning("vector delete failed: %s", exc)
            return 0
        self._table = None
        return len(snapshot_ids)

    # -- reads -----------------------------------------------------------
    def count(self) -> int:
        table = self._latest()
        if table is None:
            return 0
        try:
            return int(table.count_rows())
        except Exception:  # pragma: no cover
            return 0

    def search(self, vector: list[float], top_k: int,
               filters: SearchFilters | None = None) -> list[VectorHit]:
        table = self._latest()
        if table is None:
            return []
        query = table.search(vector, vector_column_name="vector").distance_type("cosine")
        predicate = _where_clause(filters)
        if predicate:
            query = _apply_where(query, predicate)
        rows = query.limit(top_k).to_list()
        hits: list[VectorHit] = []
        for row in rows:
            distance = float(row.get("_distance", 0.0))
            hits.append(
                VectorHit(
                    snapshot_id=row["snapshot_id"],
                    distance=distance,
                    timestamp_ms=int(row["timestamp_ms"]),
                    application=row.get("application"),
                    screen_id=row.get("screen_id", ""),
                )
            )
        return hits

    # -- maintenance -----------------------------------------------------
    def stats(self) -> VectorIndexStats:
        size = 0
        table_dir = self.root / f"{self.table_name}.lance"
        if table_dir.exists():
            size = sum(p.stat().st_size for p in table_dir.rglob("*") if p.is_file())
        return VectorIndexStats(
            index_name=self.table_name,
            rows=self.count(),
            size_bytes=size,
            has_ann_index=self._has_ann_index(),
        )

    def _has_ann_index(self) -> bool:
        table = self._latest()
        if table is None:
            return False
        try:
            return bool(table.list_indices())
        except Exception:  # pragma: no cover
            return False

    def create_ann_index(self, num_partitions: int = 256,
                         num_sub_vectors: int = 32) -> None:
        table = self.open(create=False)
        if table is None or self.count() < num_partitions * 10:
            return
        try:
            table.create_index(
                metric="cosine",
                num_partitions=num_partitions,
                num_sub_vectors=num_sub_vectors,
                vector_column_name="vector",
            )
        except TypeError:  # pragma: no cover - older signature
            table.create_index(num_partitions=num_partitions,
                               num_sub_vectors=num_sub_vectors)

    def optimize(self) -> None:
        table = self.open(create=False)
        if table is not None:
            try:
                table.optimize()
            except Exception:  # pragma: no cover
                pass

    def drop(self) -> None:
        if self.table_name in self._table_names():
            try:
                self.db.drop_table(self.table_name, ignore_missing=True)
            except TypeError:  # pragma: no cover
                self.db.drop_table(self.table_name)
        self._table = None

    def delete_all_tables(self) -> None:
        for name in self._table_names():
            if name.startswith("vectors_"):
                try:
                    self.db.drop_table(name, ignore_missing=True)
                except TypeError:  # pragma: no cover
                    self.db.drop_table(name)
        self._table = None

    def remove_storage(self) -> None:
        """Remove all LanceDB data from disk (used by index rebuild)."""
        self._table = None
        self._db = None
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)


def _where_clause(filters: SearchFilters | None) -> str:
    if filters is None:
        return ""
    parts: list[str] = []
    if filters.start_timestamp_ms is not None:
        parts.append(f"timestamp_ms >= {int(filters.start_timestamp_ms)}")
    if filters.end_timestamp_ms is not None:
        parts.append(f"timestamp_ms < {int(filters.end_timestamp_ms)}")
    if filters.application:
        parts.append("application = '" + filters.application.replace("'", "''") + "'")
    if filters.screen_id:
        parts.append("screen_id = '" + filters.screen_id.replace("'", "''") + "'")
    return " AND ".join(parts)


def _apply_where(query, predicate: str):
    try:
        return query.where(predicate, prefilter=True)
    except TypeError:  # pragma: no cover - older lancedb
        return query.where(predicate)
