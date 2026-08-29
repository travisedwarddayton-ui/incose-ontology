"""LangGraph pipeline: LanceDB concepts → FalkorDB property graph.

Derived from co-occurrence in chunks. Later we can run Qwen-driven typed
relation extraction (HAS_INPUT / HAS_OUTPUT / USES / REFERENCES) but starting
with structural edges keeps the first pass cheap and lossless.

Schema:
  (:Concept:<Type> {id, name, type, description, aliases, section_path})
  (:Chunk         {id, section_path, chapter_no, section_no, order})
  (:Concept)-[:MENTIONED_IN]->(:Chunk)
  (:Concept)-[:CO_OCCURS_WITH {count}]->(:Concept)   // undirected; written once per pair
"""
from __future__ import annotations

import os
from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .config import CHUNKS_TABLE, CONCEPTS_TABLE
from .store import connect

FALKOR_HOST = os.environ.get("INCOSE_FALKOR_HOST", "127.0.0.1")
FALKOR_PORT = int(os.environ.get("INCOSE_FALKOR_PORT", "6380"))
FALKOR_GRAPH = os.environ.get("INCOSE_FALKOR_GRAPH", "incose")


def _falkor():
    from falkordb import FalkorDB

    db = FalkorDB(host=FALKOR_HOST, port=FALKOR_PORT)
    return db.select_graph(FALKOR_GRAPH)


class State(TypedDict, total=False):
    concepts: list[dict]
    chunks: list[dict]
    cooc: list[tuple[str, str, int]]
    nodes_written: int
    edges_written: int


def node_load(state: State) -> State:
    db = connect()
    if CONCEPTS_TABLE not in db.table_names():
        raise RuntimeError("concepts table not found — run `incose build-concepts` first")
    concepts = db.open_table(CONCEPTS_TABLE).to_pandas().to_dict(orient="records")
    chunks = db.open_table(CHUNKS_TABLE).to_pandas()[
        ["chunk_id", "section_path", "chapter_no", "section_no", "order"]
    ].to_dict(orient="records")
    print(f"[falkor] loaded {len(concepts)} concepts, {len(chunks)} chunks")
    return {"concepts": concepts, "chunks": chunks}


def node_cooc(state: State) -> State:
    """For each chunk, count co-occurring concept pairs (unordered)."""
    by_chunk: dict[str, list[str]] = {}
    for c in state["concepts"]:
        for cid in c["source_chunk_ids"]:
            by_chunk.setdefault(cid, []).append(c["concept_id"])
    pair_counts: Counter[tuple[str, str]] = Counter()
    for cids in by_chunk.values():
        uniq = sorted(set(cids))
        for i, a in enumerate(uniq):
            for b in uniq[i + 1 :]:
                pair_counts[(a, b)] += 1
    cooc = [(a, b, n) for (a, b), n in pair_counts.items()]
    print(f"[falkor] derived {len(cooc)} concept co-occurrence edges")
    return {"cooc": cooc}


def node_write_nodes(state: State) -> State:
    g = _falkor()
    g.query("CREATE INDEX FOR (c:Concept) ON (c.id)")
    g.query("CREATE INDEX FOR (c:Concept) ON (c.name)")
    g.query("CREATE INDEX FOR (k:Chunk) ON (k.id)")

    # Chunks
    chunk_params = [
        {
            "id": k["chunk_id"],
            "section_path": k["section_path"],
            "chapter_no": k["chapter_no"],
            "section_no": k["section_no"],
            "order": int(k["order"]),
        }
        for k in state["chunks"]
    ]
    g.query(
        "UNWIND $rows AS r MERGE (k:Chunk {id: r.id}) "
        "SET k.section_path=r.section_path, k.chapter_no=r.chapter_no, "
        "    k.section_no=r.section_no, k.order=r.order",
        {"rows": chunk_params},
    )

    # Concepts + MENTIONED_IN
    mention_edges: list[dict] = []
    for c in state["concepts"]:
        label = c["type"]  # secondary label
        g.query(
            f"MERGE (n:Concept:{label} {{id: $id}}) "
            "SET n.name=$name, n.type=$type, n.description=$desc, "
            "    n.aliases=$aliases, n.section_path=$section_path",
            {
                "id": c["concept_id"],
                "name": c["name"],
                "type": c["type"],
                "desc": c["description"],
                "aliases": list(c["aliases"]) if c["aliases"] is not None else [],
                "section_path": c["section_path"],
            },
        )
        for cid in c["source_chunk_ids"]:
            mention_edges.append({"cid": c["concept_id"], "kid": cid})

    if mention_edges:
        g.query(
            "UNWIND $rows AS r "
            "MATCH (n:Concept {id: r.cid}), (k:Chunk {id: r.kid}) "
            "MERGE (n)-[:MENTIONED_IN]->(k)",
            {"rows": mention_edges},
        )
    print(f"[falkor] wrote {len(state['concepts'])} concept nodes, "
          f"{len(state['chunks'])} chunks, {len(mention_edges)} MENTIONED_IN edges")
    return {"nodes_written": len(state["concepts"]) + len(state["chunks"])}


def node_write_edges(state: State) -> State:
    g = _falkor()
    rows = [{"a": a, "b": b, "n": n} for (a, b, n) in state["cooc"]]
    if rows:
        g.query(
            "UNWIND $rows AS r "
            "MATCH (a:Concept {id: r.a}), (b:Concept {id: r.b}) "
            "MERGE (a)-[e:CO_OCCURS_WITH]->(b) SET e.count=r.n",
            {"rows": rows},
        )
    print(f"[falkor] wrote {len(rows)} CO_OCCURS_WITH edges")
    return {"edges_written": len(rows)}


def build_graph():
    g = StateGraph(State)
    g.add_node("load", node_load)
    g.add_node("cooc", node_cooc)
    g.add_node("write_nodes", node_write_nodes)
    g.add_node("write_edges", node_write_edges)
    g.add_edge(START, "load")
    g.add_edge("load", "cooc")
    g.add_edge("cooc", "write_nodes")
    g.add_edge("write_nodes", "write_edges")
    g.add_edge("write_edges", END)
    return g.compile()


def run() -> dict:
    graph = build_graph()
    out = graph.invoke({})
    return {
        "nodes": out.get("nodes_written", 0),
        "edges": out.get("edges_written", 0),
    }
