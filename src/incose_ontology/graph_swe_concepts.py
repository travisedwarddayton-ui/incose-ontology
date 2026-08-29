"""LangGraph: swe_chunks → Qwen concept extraction → embed → swe_concepts.

Extends graph_concepts for the software-engineering canon. Operates per
`corpus` (or across all corpora if corpus is None). Concept types include
software-specific Pattern, Quality (ISO 25010 NFR), and Capability — see
store.CONCEPT_TYPES.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from . import coder
from .config import CHECKPOINT_DB, STATE_DIR, SWE_CHUNKS_TABLE
from .embed import embed_documents, embedding_dim
from .store import (
    CONCEPT_TYPES,
    connect,
    ensure_swe_concepts_table,
    upsert_swe_concepts,
)

import qwen_client  # type: ignore[import-not-found]


SYSTEM_PROMPT = """You extract a *software-engineering* ontology from text.

Return ONLY a JSON object with key "concepts" (array). Each concept has:
  - name: short canonical noun phrase (Title Case)
  - type: one of Process, Method, Pattern, Artifact, Term, Role, Standard, Quality, Capability
  - description: one sentence grounded in the text
  - aliases: array of synonyms/abbreviations seen in the text (may be empty)

Type guide:
  - Process: an end-to-end engineering activity (Continuous Delivery, Code Review)
  - Method: a way of working (TDD, Pair Programming, Event Storming)
  - Pattern: a reusable design/architecture pattern (Circuit Breaker, CQRS, Saga, Hexagonal Architecture)
  - Artifact: a concrete thing produced or consumed (ADR, OpenAPI spec, Runbook, Microservice)
  - Term: a definitional concept (Bounded Context, Idempotency, Eventual Consistency)
  - Role: a person/team responsibility (SRE, Tech Lead, Platform Engineer)
  - Standard: a published spec/template/standard (12-Factor App, ISO 25010, REST, arc42)
  - Quality: a non-functional quality attribute (Performance, Security, Maintainability, Availability)
  - Capability: a business or system capability (Order Fulfilment, Identity Management)

Rules:
- Only extract concepts CENTRAL to the passage. Skip generic nouns ("system", "code") unless the passage defines them specifically.
- Prefer multi-word canonical phrases over single words.
- If the passage describes a quality attribute (e.g. "the system should be highly available"), extract the quality (Availability) not the sentence.
- Empty array is fine if nothing significant is defined."""


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


def _extract_one(client: "qwen_client.QwenClient", section_path: str, text: str) -> list[dict]:
    user = f"Section: {section_path}\n\nText:\n{text}\n\nReturn JSON."
    resp = client.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        max_tokens=900,
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    content = resp["choices"][0]["message"]["content"]
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        return []
    out: list[dict] = []
    for c in obj.get("concepts") or []:
        name = (c.get("name") or "").strip()
        ctype = (c.get("type") or "").strip()
        if not name or ctype not in CONCEPT_TYPES:
            continue
        out.append(
            {
                "name": name,
                "type": ctype,
                "description": (c.get("description") or "").strip(),
                "aliases": [a.strip() for a in (c.get("aliases") or []) if a and a.strip()],
            }
        )
    return out


class State(TypedDict, total=False):
    corpus_filter: str | None
    chunk_limit: int | None
    raw_concepts: list[dict]
    merged: list[dict]
    vectors: list[list[float]]
    written: int


def node_load_chunks(state: State) -> State:
    db = connect()
    table = db.open_table(SWE_CHUNKS_TABLE)
    df = table.to_pandas()
    if state.get("corpus_filter"):
        df = df[df["corpus"] == state["corpus_filter"]]
    if state.get("chunk_limit"):
        df = df.head(state["chunk_limit"])
    print(f"[swe-concepts] loaded {len(df)} chunks "
          f"(corpus_filter={state.get('corpus_filter')!r})")
    client = qwen_client.QwenClient()
    raw: list[dict] = []
    for _, row in df.iterrows():
        try:
            cs = _extract_one(client, row["section_path"], row["text"])
        except Exception as e:  # noqa: BLE001
            print(f"[swe-concepts] failed for {row['chunk_id']}: {e}")
            continue
        for c in cs:
            c["source_chunk_ids"] = [row["chunk_id"]]
            c["source_corpora"] = [row["corpus"]]
            c["section_path"] = row["section_path"]
            c["_origin_corpus"] = row["corpus"]
            raw.append(c)
    print(f"[swe-concepts] extracted {len(raw)} raw mentions; qwen calls={client.calls}")
    return {"raw_concepts": raw}


def node_merge(state: State) -> State:
    by_key: dict[tuple[str, str], dict] = {}
    for c in state["raw_concepts"]:
        key = (_normalize_name(c["name"]), c["type"])
        if key in by_key:
            cur = by_key[key]
            cur["source_chunk_ids"].extend(c["source_chunk_ids"])
            cur["source_corpora"].extend(c["source_corpora"])
            cur["aliases"] = sorted({*cur["aliases"], *c["aliases"]})
            if len(c["description"]) > len(cur["description"]):
                cur["description"] = c["description"]
        else:
            by_key[key] = {
                **c,
                "source_chunk_ids": list(c["source_chunk_ids"]),
                "source_corpora": list(c["source_corpora"]),
            }
    merged: list[dict] = []
    for (norm, _), c in by_key.items():
        c["concept_id"] = "ks_" + hashlib.sha1(f"{norm}|{c['type']}".encode()).hexdigest()[:14]
        c["corpus"] = c.pop("_origin_corpus", "")
        # Dedup the corpora list
        c["source_corpora"] = sorted(set(c["source_corpora"]))
        merged.append(c)
    print(f"[swe-concepts] merged into {len(merged)} unique concepts "
          f"(cross-corpus: {sum(1 for c in merged if len(c['source_corpora']) > 1)})")
    return {"merged": merged}


def node_pause_coder(state: State) -> State:
    print("[swe-concepts] pausing vllm-coder.service for embedder…")
    coder.stop()
    return {}


def node_embed(state: State) -> State:
    merged = state["merged"]
    texts = [f"{c['name']} ({c['type']}): {c['description']}" for c in merged]
    vectors = embed_documents(texts)
    print(f"[swe-concepts] embedded {len(vectors)} concept descriptions")
    return {"vectors": vectors}


def node_resume_coder(state: State) -> State:
    print("[swe-concepts] restarting vllm-coder.service (waiting for ready)…")
    try:
        coder.start_and_wait()
    except (RuntimeError, OSError) as e:
        # Resume happens AFTER concept embedding succeeds; node_write doesn't
        # touch the coder, so a failure here is non-fatal for this run.
        print(f"[swe-concepts] WARN: restart failed ({e})")
    return {}


def node_write(state: State) -> State:
    db = connect()
    table = ensure_swe_concepts_table(db, embedding_dim())
    rows = [{**c, "vector": v} for c, v in zip(state["merged"], state["vectors"])]
    n = upsert_swe_concepts(table, rows)
    print(f"[swe-concepts] upserted {n} concepts")
    return {"written": n}


def build_graph():
    g = StateGraph(State)
    g.add_node("load_chunks", node_load_chunks)
    g.add_node("merge", node_merge)
    g.add_node("pause_coder", node_pause_coder)
    g.add_node("embed", node_embed)
    g.add_node("write", node_write)
    g.add_node("resume_coder", node_resume_coder)
    g.add_edge(START, "load_chunks")
    g.add_edge("load_chunks", "merge")
    g.add_edge("merge", "pause_coder")
    g.add_edge("pause_coder", "embed")
    g.add_edge("embed", "write")
    g.add_edge("write", "resume_coder")
    g.add_edge("resume_coder", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver.from_conn_string(str(CHECKPOINT_DB))
    return g, saver


def run(corpus_filter: str | None = None, chunk_limit: int | None = None) -> int:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        thread = f"swe-concepts-{corpus_filter or 'all'}-{chunk_limit or 'all'}"
        out = graph.invoke(
            {"corpus_filter": corpus_filter, "chunk_limit": chunk_limit},
            config={"configurable": {"thread_id": thread}},
        )
    return out.get("written", 0)
