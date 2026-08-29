"""LangGraph: source corpus directory → blocks → chunks → embeddings → swe_chunks.

Generalises graph_chunks for the software-engineering canon. Auto-dispatches
to the right parser per file extension and tags every chunk with `corpus`.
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
from .parse import Block
from .parse_asciidoc import parse_directory as parse_adoc_dir
from .parse_markdown import parse_directory as parse_md_dir
from .parse_pdf import parse_file as parse_pdf_file
from .store import connect, ensure_swe_chunks_table, upsert_swe_chunks


class State(TypedDict, total=False):
    corpus: str
    source_path: str
    chunks: list[dict]
    vectors: list[list[float]]
    written: int


def _iter_blocks(corpus: str, source_path: Path) -> list[Block]:
    """Pick the right parser(s) based on what's in source_path."""
    if source_path.is_file():
        suffix = source_path.suffix.lower()
        if suffix == ".pdf":
            return list(parse_pdf_file(source_path))
        if suffix == ".md":
            from .parse_markdown import parse_file as parse_md_file
            return list(parse_md_file(source_path))
        if suffix == ".adoc":
            from .parse_asciidoc import parse_file as parse_adoc_file
            return list(parse_adoc_file(source_path))
        raise ValueError(f"unsupported file type: {source_path}")

    # Directory: dispatch by what's present. Prefer Markdown, then AsciiDoc.
    blocks: list[Block] = []
    md = list(source_path.glob("**/*.md"))
    adoc = list(source_path.glob("**/*.adoc"))
    pdfs = list(source_path.glob("**/*.pdf"))

    if md:
        # Filter: skip translation paths for 12-factor-style multi-lang repos.
        # Heuristic — for content/{lang}/*.md, keep only English.
        def _keep(p: Path) -> bool:
            parts = p.relative_to(source_path).parts
            for i, part in enumerate(parts):
                if part in {"content", "locales", "i18n"} and i + 1 < len(parts):
                    return parts[i + 1] in {"en", "english", "en-us", "en-gb"}
            return True
        kept_md = [p for p in md if _keep(p)]
        # If filtering kills all files, fall back to unfiltered.
        if not kept_md:
            kept_md = md
        for p in sorted(kept_md):
            from .parse_markdown import parse_file as parse_md_file
            order = blocks[-1].order if blocks else 0
            blocks.extend(parse_md_file(p, start_order=order))
    if adoc:
        from .parse_asciidoc import parse_file as parse_adoc_file
        # Skip master template files that only `include::` others.
        for p in sorted(adoc):
            if p.name.startswith("arc42-template") or p.name == "config.adoc":
                continue
            order = blocks[-1].order if blocks else 0
            blocks.extend(parse_adoc_file(p, start_order=order))
    if pdfs:
        for p in sorted(pdfs):
            order = blocks[-1].order if blocks else 0
            blocks.extend(parse_pdf_file(p, start_order=order))

    if not blocks:
        raise RuntimeError(f"no parseable files found under {source_path}")
    return blocks


def _chunk_record(c: Chunk, corpus: str) -> dict:
    return {
        "chunk_id": f"{corpus}_{c.chunk_id}",
        "corpus": corpus,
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
    blocks = _iter_blocks(state["corpus"], Path(state["source_path"]))
    chunks = [_chunk_record(c, state["corpus"]) for c in pack(blocks)]
    print(f"[swe:{state['corpus']}] parsed {len(blocks)} blocks → {len(chunks)} chunks")
    return {"chunks": chunks}


def node_embed(state: State) -> State:
    chunks = state["chunks"]
    texts = [f"{c['section_path']}\n\n{c['text']}" for c in chunks]
    print(f"[swe:{state['corpus']}] embedding {len(texts)} chunks…")
    vectors = embed_documents(texts)
    print(f"[swe:{state['corpus']}] got {len(vectors)} vectors")
    return {"vectors": vectors}


def node_write(state: State) -> State:
    chunks = state["chunks"]
    vectors = state["vectors"]
    db = connect()
    table = ensure_swe_chunks_table(db, embedding_dim())
    rows = [{**c, "vector": v} for c, v in zip(chunks, vectors)]
    n = upsert_swe_chunks(table, rows)
    print(f"[swe:{state['corpus']}] upserted {n} chunks into {table.name}")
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


def run(corpus: str, source_path: str) -> int:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        thread = "swe-" + hashlib.sha1(f"{corpus}|{source_path}".encode()).hexdigest()[:10]
        out = graph.invoke(
            {"corpus": corpus, "source_path": source_path},
            config={"configurable": {"thread_id": thread}},
        )
    return out.get("written", 0)
