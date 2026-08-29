"""Hybrid retrieval: dense (Qwen3-Embedding-8B) + sparse (LanceDB FTS / tantivy),
fused with Reciprocal Rank Fusion, then optionally reranked with Qwen3-Reranker.

For requirements work the structural / lexical signals matter as much as
semantics — exact tokens like "ISO/IEC/IEEE 15288", "4.3.2", "V&V" need sparse
recall, while concept-shaped queries ("how do I validate a thermal margin
requirement?") need dense. RRF is parameter-free and robust to scale mismatch
between the two rankers.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import CHUNKS_TABLE
from .embed import embed_query
from .store import connect


_DEFAULT_TABLE = CHUNKS_TABLE


@dataclass
class HybridHit:
    chunk_id: str
    section_path: str
    text: str
    dense_rank: int | None
    fts_rank: int | None
    rrf_score: float
    rerank_score: float | None = None


def _ensure_fts_index(table_name: str = _DEFAULT_TABLE) -> None:
    db = connect()
    table = db.open_table(table_name)
    try:
        # Idempotent: create_fts_index errors if it already exists on most lance versions.
        existing = {idx.name for idx in table.list_indices()}  # type: ignore[attr-defined]
        if any("text" in n for n in existing):
            return
    except Exception:  # noqa: BLE001 — list_indices not present on older builds
        pass
    print(f"[hybrid] creating FTS index on {table_name}.text (one-time)…")
    table.create_fts_index("text", replace=False)


def _dense_search(query: str, k: int, table_name: str, corpus: str | None) -> list[dict]:
    db = connect()
    table = db.open_table(table_name)
    vec = embed_query(query)
    q = table.search(vec).limit(k)
    if corpus:
        q = q.where(f"corpus = '{corpus}'")
    df = q.to_pandas()
    return df.to_dict(orient="records")


def _fts_search(query: str, k: int, table_name: str, corpus: str | None) -> list[dict]:
    db = connect()
    table = db.open_table(table_name)
    q = table.search(query, query_type="fts").limit(k)
    if corpus:
        q = q.where(f"corpus = '{corpus}'")
    df = q.to_pandas()
    return df.to_dict(orient="records")


def _rrf(rankings: list[list[dict]], key: str = "chunk_id", k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion across N ranked lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            scores[row[key]] = scores.get(row[key], 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search_chunks(
    query: str,
    k_dense: int = 50,
    k_fts: int = 50,
    k_final: int = 8,
    rerank: bool = False,
    rerank_pool: int = 30,
    table_name: str = _DEFAULT_TABLE,
    corpus: str | None = None,
) -> list[HybridHit]:
    """Dense + sparse + RRF, optional Qwen3-Reranker over the fused top-`rerank_pool`.

    `table_name` picks the LanceDB table (`incose_chunks` default, `swe_chunks` for
    the software canon). `corpus` further restricts to a single corpus within
    that table (e.g. `12factor`, `arc42`, `c4model`); ignored if the table has no
    `corpus` column.
    """
    _ensure_fts_index(table_name)
    dense = _dense_search(query, k_dense, table_name, corpus)
    sparse = _fts_search(query, k_fts, table_name, corpus)

    dense_rank = {r["chunk_id"]: i + 1 for i, r in enumerate(dense)}
    fts_rank = {r["chunk_id"]: i + 1 for i, r in enumerate(sparse)}
    rrf_scores = _rrf([dense, sparse])

    # Pool: union, sorted by RRF.
    by_id: dict[str, dict] = {r["chunk_id"]: r for r in dense}
    for r in sparse:
        by_id.setdefault(r["chunk_id"], r)
    fused = sorted(by_id.values(), key=lambda r: rrf_scores[r["chunk_id"]], reverse=True)

    if rerank:
        from .reranker import rerank as _qrr

        pool = fused[:rerank_pool]
        passages = [f"{r['section_path']}\n\n{r['text']}" for r in pool]
        scores = _qrr(query, passages)
        ranked = sorted(zip(pool, scores), key=lambda p: p[1], reverse=True)
        out = []
        for row, rs in ranked[:k_final]:
            out.append(
                HybridHit(
                    chunk_id=row["chunk_id"],
                    section_path=row["section_path"],
                    text=row["text"],
                    dense_rank=dense_rank.get(row["chunk_id"]),
                    fts_rank=fts_rank.get(row["chunk_id"]),
                    rrf_score=rrf_scores[row["chunk_id"]],
                    rerank_score=float(rs),
                )
            )
        return out

    return [
        HybridHit(
            chunk_id=row["chunk_id"],
            section_path=row["section_path"],
            text=row["text"],
            dense_rank=dense_rank.get(row["chunk_id"]),
            fts_rank=fts_rank.get(row["chunk_id"]),
            rrf_score=rrf_scores[row["chunk_id"]],
        )
        for row in fused[:k_final]
    ]
