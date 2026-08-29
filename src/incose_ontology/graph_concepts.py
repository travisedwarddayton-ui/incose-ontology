"""LangGraph pipeline: chunks → Qwen entity extraction → embed → LanceDB.

Reads the chunks table written by graph_chunks. For each chunk, asks the local
Qwen vLLM to extract typed concepts (Process, Method, Artifact, Term, Role,
Standard). Concepts with the same normalised name are merged across chunks —
descriptions get the longest, source_chunk_ids accumulate.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import CHECKPOINT_DB, CHUNKS_TABLE, STATE_DIR
from .embed import embed_documents, embedding_dim
from .store import CONCEPT_TYPES, connect, ensure_concepts_table, upsert_concepts

import qwen_client  # type: ignore[import-not-found]


def _systemctl(action: str) -> None:
    subprocess.run(["systemctl", "--user", action, "vllm-coder.service"], check=True)


SYSTEM_PROMPT = """You extract a systems engineering ontology from text.
Return ONLY a JSON object with key "concepts" (array). Each concept has:
  - name: short canonical noun phrase (Title Case)
  - type: one of Process, Method, Artifact, Term, Role, Standard
  - description: one sentence grounded in the text
  - aliases: array of synonyms/abbreviations seen in the text (may be empty)

Rules:
- Only extract concepts that are CENTRAL to the passage, not every noun.
- Skip generic words ("system", "process") unless the text defines them specifically.
- Prefer multi-word phrases ("Requirements Analysis Process") over single words.
- Empty array is fine if nothing significant is defined."""


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


def _extract_one(client: qwen_client.QwenClient, section_path: str, text: str) -> list[dict]:
    user = f"Section: {section_path}\n\nText:\n{text}\n\nReturn JSON."
    resp = client.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        max_tokens=800,
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    content = resp["choices"][0]["message"]["content"]
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        return []
    concepts = obj.get("concepts") or []
    out: list[dict] = []
    for c in concepts:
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
    chunk_limit: int | None
    raw_concepts: list[dict]
    merged: list[dict]
    vectors: list[list[float]]
    written: int


def node_load_chunks(state: State) -> State:
    db = connect()
    table = db.open_table(CHUNKS_TABLE)
    df = table.to_pandas()
    limit = state.get("chunk_limit")
    if limit:
        df = df.head(limit)
    print(f"[concepts] loaded {len(df)} chunks")
    client = qwen_client.QwenClient()
    raw: list[dict] = []
    for _, row in df.iterrows():
        try:
            cs = _extract_one(client, row["section_path"], row["text"])
        except Exception as e:  # noqa: BLE001
            print(f"[concepts] extraction failed for {row['chunk_id']}: {e}")
            continue
        for c in cs:
            c["source_chunk_ids"] = [row["chunk_id"]]
            c["section_path"] = row["section_path"]
            raw.append(c)
    print(f"[concepts] extracted {len(raw)} raw concept mentions; qwen stats={client.calls} calls")
    return {"raw_concepts": raw}


def node_merge(state: State) -> State:
    by_key: dict[tuple[str, str], dict] = {}
    for c in state["raw_concepts"]:
        key = (_normalize_name(c["name"]), c["type"])
        if key in by_key:
            cur = by_key[key]
            cur["source_chunk_ids"].extend(c["source_chunk_ids"])
            cur["aliases"] = sorted({*cur["aliases"], *c["aliases"]})
            if len(c["description"]) > len(cur["description"]):
                cur["description"] = c["description"]
        else:
            by_key[key] = {**c, "source_chunk_ids": list(c["source_chunk_ids"])}
    merged: list[dict] = []
    for (norm, _), c in by_key.items():
        concept_id = "k_" + hashlib.sha1(f"{norm}|{c['type']}".encode()).hexdigest()[:14]
        c["concept_id"] = concept_id
        merged.append(c)
    print(f"[concepts] merged into {len(merged)} unique concepts")
    return {"merged": merged}


def node_pause_coder(state: State) -> State:
    print("[concepts] pausing vllm-coder.service to free GPU for embedder…")
    try:
        _systemctl("stop")
    except subprocess.CalledProcessError as e:
        print(f"[concepts] WARN: stop failed ({e}); proceeding (embedder will pick CPU if needed)")
    return {}


def node_embed(state: State) -> State:
    merged = state["merged"]
    texts = [f"{c['name']} ({c['type']}): {c['description']}" for c in merged]
    vectors = embed_documents(texts)
    print(f"[concepts] embedded {len(vectors)} concept descriptions")
    return {"vectors": vectors}


def node_resume_coder(state: State) -> State:
    print("[concepts] restarting vllm-coder.service…")
    try:
        _systemctl("start")
    except subprocess.CalledProcessError as e:
        print(f"[concepts] WARN: restart failed ({e}); coder service not running")
    return {}


def node_write(state: State) -> State:
    db = connect()
    table = ensure_concepts_table(db, embedding_dim())
    rows = [{**c, "vector": v} for c, v in zip(state["merged"], state["vectors"])]
    n = upsert_concepts(table, rows)
    print(f"[concepts] upserted {n} concepts into LanceDB")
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


def run(chunk_limit: int | None = None) -> int:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        out = graph.invoke(
            {"chunk_limit": chunk_limit},
            config={"configurable": {"thread_id": f"concepts-{chunk_limit or 'all'}"}},
        )
    return out.get("written", 0)
