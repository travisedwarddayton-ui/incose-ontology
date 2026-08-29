"""LangGraph pipeline: EPUB → blocks → chunks → embeddings → LanceDB.

State checkpoints to SQLite so a failure mid-embed doesn't waste the prior parse.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .chunk import Chunk, pack
from .config import CHECKPOINT_DB, STATE_DIR
from .embed import embed_documents, embedding_dim
from .parse import parse_epub
from .store import connect, ensure_chunks_table, upsert_chunks


class State(TypedDict, total=False):
    epub_path: str
    chunks: list[dict]
    vectors: list[list[float]]
    written: int


def _chunk_record(c: Chunk) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "order": c.order,
        "chapter_no": c.chapter_no,
        "chapter_title": c.chapter_title,
        "section_no": c.section_no,
        "section_title": c.section_title,
        "section_path": c.section_path,
        "text": c.text,
        "token_count": c.token_count,
    }


def node_parse(state: State) -> State:
    blocks = list(parse_epub(Path(state["epub_path"])))
    chunks = [_chunk_record(c) for c in pack(blocks)]
    print(f"[parse] {len(blocks)} blocks → {len(chunks)} chunks")
    return {"chunks": chunks}


def node_embed(state: State) -> State:
    chunks = state["chunks"]
    texts = [f"{c['section_path']}\n\n{c['text']}" for c in chunks]
    print(f"[embed] embedding {len(texts)} chunks…")
    vectors = embed_documents(texts)
    print(f"[embed] got {len(vectors)} vectors (dim={len(vectors[0]) if vectors else 0})")
    return {"vectors": vectors}


def node_write(state: State) -> State:
    chunks = state["chunks"]
    vectors = state["vectors"]
    dim = embedding_dim()
    db = connect()
    table = ensure_chunks_table(db, dim)
    rows = [{**c, "vector": v} for c, v in zip(chunks, vectors)]
    n = upsert_chunks(table, rows)
    print(f"[write] upserted {n} chunks into LanceDB")
    return {"written": n}


def build_graph():
    g = StateGraph(State)
    g.add_node("parse", node_parse)
    g.add_node("embed", node_embed)
    g.add_node("write", node_write)
    g.add_edge(START, "parse")
    g.add_edge("parse", "embed")
    g.add_edge("embed", "write")
    g.add_edge("write", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver.from_conn_string(str(CHECKPOINT_DB))
    return g, saver


def run(epub_path: str) -> int:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        thread_id = hashlib.sha1(epub_path.encode()).hexdigest()[:12]
        out = graph.invoke(
            {"epub_path": epub_path},
            config={"configurable": {"thread_id": f"chunks-{thread_id}"}},
        )
    return out.get("written", 0)
