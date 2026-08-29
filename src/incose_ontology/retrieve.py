"""Query helpers: vector search over chunks and concepts."""
from __future__ import annotations

from dataclasses import dataclass

from .config import CHUNKS_TABLE, CONCEPTS_TABLE
from .embed import embed_query
from .store import connect


@dataclass
class ChunkHit:
    chunk_id: str
    section_path: str
    text: str
    distance: float


@dataclass
class ConceptHit:
    name: str
    type: str
    description: str
    section_path: str
    distance: float


def search_chunks(query: str, k: int = 8) -> list[ChunkHit]:
    db = connect()
    table = db.open_table(CHUNKS_TABLE)
    vec = embed_query(query)
    df = table.search(vec).limit(k).to_pandas()
    return [
        ChunkHit(
            chunk_id=row["chunk_id"],
            section_path=row["section_path"],
            text=row["text"],
            distance=float(row["_distance"]),
        )
        for _, row in df.iterrows()
    ]


def search_concepts(query: str, k: int = 10) -> list[ConceptHit]:
    db = connect()
    if CONCEPTS_TABLE not in db.table_names():
        return []
    table = db.open_table(CONCEPTS_TABLE)
    vec = embed_query(query)
    df = table.search(vec).limit(k).to_pandas()
    return [
        ConceptHit(
            name=row["name"],
            type=row["type"],
            description=row["description"],
            section_path=row["section_path"],
            distance=float(row["_distance"]),
        )
        for _, row in df.iterrows()
    ]
