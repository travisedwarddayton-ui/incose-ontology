"""LanceDB tables: incose_chunks (text RAG) and incose_concepts (typed entities)."""
from __future__ import annotations

from typing import Iterable

import lancedb
import pyarrow as pa

from .config import CHUNKS_TABLE, CONCEPTS_TABLE, LANCE_URI, SWE_CHUNKS_TABLE, SWE_CONCEPTS_TABLE

# Extended for the software-engineering canon: Pattern (CQRS, Circuit Breaker, …),
# Quality (ISO 25010 NFR types: Performance, Security, Maintainability, …),
# Capability (business/system capabilities, e.g. "Order Fulfilment").
CONCEPT_TYPES = (
    "Process", "Method", "Pattern", "Artifact", "Term", "Role", "Standard",
    "Quality", "Capability",
)


def _chunks_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("chunk_id", pa.string()),
            ("order", pa.int32()),
            ("chapter_no", pa.string()),
            ("chapter_title", pa.string()),
            ("section_no", pa.string()),
            ("section_title", pa.string()),
            ("section_path", pa.string()),
            ("text", pa.string()),
            ("token_count", pa.int32()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def _concepts_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("concept_id", pa.string()),
            ("name", pa.string()),
            ("type", pa.string()),
            ("description", pa.string()),
            ("aliases", pa.list_(pa.string())),
            ("source_chunk_ids", pa.list_(pa.string())),
            ("section_path", pa.string()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def connect() -> lancedb.DBConnection:
    return lancedb.connect(LANCE_URI)


def ensure_chunks_table(db: lancedb.DBConnection, dim: int):
    if CHUNKS_TABLE not in db.table_names():
        return db.create_table(CHUNKS_TABLE, schema=_chunks_schema(dim))
    return db.open_table(CHUNKS_TABLE)


def ensure_concepts_table(db: lancedb.DBConnection, dim: int):
    if CONCEPTS_TABLE not in db.table_names():
        return db.create_table(CONCEPTS_TABLE, schema=_concepts_schema(dim))
    return db.open_table(CONCEPTS_TABLE)


def upsert_chunks(table, rows: Iterable[dict]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    table.merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
    return len(rows)


def upsert_concepts(table, rows: Iterable[dict]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    table.merge_insert("concept_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
    return len(rows)


# ─── software-canon variants (carry a `corpus` column) ─────────────────────


def _swe_chunks_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("chunk_id", pa.string()),
            ("corpus", pa.string()),
            ("order", pa.int32()),
            ("chapter_no", pa.string()),
            ("chapter_title", pa.string()),
            ("section_no", pa.string()),
            ("section_title", pa.string()),
            ("section_path", pa.string()),
            ("text", pa.string()),
            ("token_count", pa.int32()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def _swe_concepts_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            ("concept_id", pa.string()),
            ("corpus", pa.string()),
            ("name", pa.string()),
            ("type", pa.string()),
            ("description", pa.string()),
            ("aliases", pa.list_(pa.string())),
            ("source_chunk_ids", pa.list_(pa.string())),
            ("source_corpora", pa.list_(pa.string())),
            ("section_path", pa.string()),
            ("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def ensure_swe_chunks_table(db: lancedb.DBConnection, dim: int):
    # table_names() on LanceDB Cloud can be stale; open-first is more reliable.
    try:
        return db.open_table(SWE_CHUNKS_TABLE)
    except Exception:  # noqa: BLE001 — lancedb raises various subtypes per backend
        return db.create_table(SWE_CHUNKS_TABLE, schema=_swe_chunks_schema(dim))


def ensure_swe_concepts_table(db: lancedb.DBConnection, dim: int):
    try:
        return db.open_table(SWE_CONCEPTS_TABLE)
    except Exception:  # noqa: BLE001
        return db.create_table(SWE_CONCEPTS_TABLE, schema=_swe_concepts_schema(dim))


def upsert_swe_chunks(table, rows: Iterable[dict]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    table.merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
    return len(rows)


def upsert_swe_concepts(table, rows: Iterable[dict]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    table.merge_insert("concept_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
    return len(rows)
