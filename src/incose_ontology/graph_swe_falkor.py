"""LangGraph: swe LanceDB tables → swe FalkorDB graph.

Mirrors graph_falkor but targets the `swe` FalkorDB graph (same container,
distinct graph name) and includes the corpus tag on every node.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .config import SWE_CHUNKS_TABLE, SWE_CONCEPTS_TABLE, SWE_FALKOR_GRAPH
from .store import connect

FALKOR_HOST = os.environ.get("INCOSE_FALKOR_HOST", "127.0.0.1")
FALKOR_PORT = int(os.environ.get("INCOSE_FALKOR_PORT", "6380"))


def _falkor():
    from falkordb import FalkorDB

    db = FalkorDB(host=FALKOR_HOST, port=FALKOR_PORT)
    return db.select_graph(SWE_FALKOR_GRAPH)


class State(TypedDict, total=False):
    concepts: list[dict]
    chunks: list[dict]
    cooc: list[tuple[str, str, int]]
    nodes_written: int
    edges_written: int


def node_load(state: State) -> State:
    db = connect()
    names = db.table_names()
    if SWE_CONCEPTS_TABLE not in names:
        raise RuntimeError("swe_concepts table not found — run `incose swe-build-concepts` first")
    concepts = db.open_table(SWE_CONCEPTS_TABLE).to_pandas().to_dict(orient="records")
    chunks = db.open_table(SWE_CHUNKS_TABLE).to_pandas()[
        ["chunk_id", "corpus", "section_path", "chapter_no", "section_no", "order"]
    ].to_dict(orient="records")
    print(f"[swe-falkor] loaded {len(concepts)} concepts, {len(chunks)} chunks")
    return {"concepts": concepts, "chunks": chunks}


def node_cooc(state: State) -> State:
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
    print(f"[swe-falkor] derived {len(cooc)} co-occurrence edges")
    return {"cooc": cooc}


def node_write_nodes(state: State) -> State:
    g = _falkor()
    g.query("CREATE INDEX FOR (c:Concept) ON (c.id)")
    g.query("CREATE INDEX FOR (c:Concept) ON (c.name)")
    g.query("CREATE INDEX FOR (k:Chunk) ON (k.id)")
    g.query("CREATE INDEX FOR (c:Concept) ON (c.corpus)")

    chunk_params = [
        {
            "id": k["chunk_id"],
            "corpus": k["corpus"],
            "section_path": k["section_path"],
            "chapter_no": str(k["chapter_no"]),
            "section_no": str(k["section_no"]),
            "order": int(k["order"]),
        }
        for k in state["chunks"]
    ]
    g.query(
        "UNWIND $rows AS r MERGE (k:Chunk {id: r.id}) "
        "SET k.corpus=r.corpus, k.section_path=r.section_path, "
        "    k.chapter_no=r.chapter_no, k.section_no=r.section_no, k.order=r.order",
        {"rows": chunk_params},
    )

    mention_edges: list[dict] = []
    for c in state["concepts"]:
        label = c["type"]
        g.query(
            f"MERGE (n:Concept:{label} {{id: $id}}) "
            "SET n.name=$name, n.type=$type, n.description=$desc, "
            "    n.aliases=$aliases, n.section_path=$section_path, "
            "    n.corpus=$corpus, n.source_corpora=$source_corpora",
            {
                "id": c["concept_id"],
                "name": c["name"],
                "type": c["type"],
                "desc": c["description"],
                "aliases": list(c["aliases"]) if c["aliases"] is not None else [],
                "section_path": c["section_path"],
                "corpus": c.get("corpus", ""),
                "source_corpora": list(c.get("source_corpora") or []),
            },
        )
        for cid in c["source_chunk_ids"]:
            mention_edges.append({"cid": c["concept_id"], "kid": cid})

    if mention_edges:
        g.query(
            "UNWIND $rows AS r MATCH (n:Concept {id: r.cid}), (k:Chunk {id: r.kid}) "
            "MERGE (n)-[:MENTIONED_IN]->(k)",
            {"rows": mention_edges},
        )
    print(f"[swe-falkor] wrote {len(state['concepts'])} concept nodes, "
          f"{len(state['chunks'])} chunks, {len(mention_edges)} MENTIONED_IN edges")
    return {"nodes_written": len(state["concepts"]) + len(state["chunks"])}


def node_write_edges(state: State) -> State:
    g = _falkor()
    rows = [{"a": a, "b": b, "n": n} for (a, b, n) in state["cooc"]]
    if rows:
        g.query(
            "UNWIND $rows AS r MATCH (a:Concept {id: r.a}), (b:Concept {id: r.b}) "
            "MERGE (a)-[e:CO_OCCURS_WITH]->(b) SET e.count=r.n",
            {"rows": rows},
        )
    print(f"[swe-falkor] wrote {len(rows)} CO_OCCURS_WITH edges")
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
    return {"nodes": out.get("nodes_written", 0), "edges": out.get("edges_written", 0)}
