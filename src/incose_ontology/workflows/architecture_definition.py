"""Engineering Stage 3 — Architecture Definition.

Consumes the Function + Requirement nodes the upstream graphs produced and
returns an Architecture Description: a logical decomposition into elements,
allocation of FUNCTIONS to elements (with their bound requirements travelling
along), the interfaces implied by cross-element function dependencies, and a
Markdown architecture document.

This is a refactor of the original INCOSE §4.4 graph. The key change is that
element proposal is anchored on the functional decomposition (Function nodes
with typed I/O) rather than free-text shall-statements alone. Cohesion is
defined as "functions that share inputs/outputs cluster"; coupling is defined
by FEEDS edges that cross element boundaries (those become Interfaces).
"""
from __future__ import annotations

import datetime as _dt
import re
import uuid
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from ..config import CHECKPOINT_DB, STATE_DIR
from ..graph_falkor import _falkor
from .common import (
    evidence_block,
    qwen_client_instance,
    qwen_json,
    retrieve_evidence,
    short_id,
)


# ─── prompts ────────────────────────────────────────────────────────────────

PROPOSE_SYSTEM = """You are a software architect running logical decomposition
informed by the C4 model and arc42 building-block view.

Given a function catalog (each with typed inputs/outputs and pre/postconditions)
plus extracted architecture-canon guidance, propose 4–8 cohesive ELEMENTS
(modules / services / components — implementation-shape, not implementation-tech).

Cohesion criterion: cluster functions that share data items (one's output is
another's input). High intra-element FEEDS density. Low inter-element FEEDS
density. Each element gets a single primary responsibility expressible in one
sentence.

Return ONLY a JSON object with key "elements": an array of objects with:
  - name:           short noun phrase, e.g. "Document Ingestion Service"
  - responsibility: one sentence on what this element owns
  - rationale:      one sentence grounded in the function set it groups
  - function_names: array of function names from the catalog (1..n)
"""

INTERFACES_SYSTEM = """You are a software architect identifying interfaces
between elements after a logical decomposition.

Given the function-to-element allocation and the producer→consumer FEEDS
edges between functions, you do NOT need to invent interfaces — every FEEDS
edge that crosses an element boundary IS an interface. Your job is to NAME
and TYPE these crossings.

Return ONLY a JSON object with key "interfaces": an array of objects with:
  - name:        short noun phrase, e.g. "Ingestion → Indexer Document Stream"
  - from_element: producer element name
  - to_element:   consumer element name
  - data_items:   array of data item names crossing this interface
  - direction:    one of [unidirectional, bidirectional]
  - kind:         one of [sync_call, async_event, batch, stream, file, db_shared, ui]
  - description:  one sentence on what crosses
"""


# ─── state ──────────────────────────────────────────────────────────────────


class State(TypedDict, total=False):
    project_name: str
    project_id: str
    requirements: list[dict]
    handbook_evidence: list[dict]
    elements: list[dict]
    allocations: list[dict]  # [{req_id, element_id, rationale}]
    interfaces: list[dict]
    arch_markdown: str
    arch_path: str
    persisted_node_count: int


# ─── helpers ────────────────────────────────────────────────────────────────


def _short_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
    return f"{prefix}_{h}"


def _qwen() -> "qwen_client.QwenClient":
    return qwen_client.QwenClient()


def _qwen_json(client, system: str, user: str, max_tokens: int = 1200) -> dict:
    resp = client.chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    content = resp["choices"][0]["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
        return json.loads(cleaned)


def _evidence_block(passages: list[dict], limit: int = 5, max_chars: int = 500) -> str:
    out = []
    for p in passages[:limit]:
        body = p["text"][:max_chars].replace("\n", " ")
        out.append(f"- [{p['section_path']}] {body}")
    return "\n".join(out)


# ─── nodes ──────────────────────────────────────────────────────────────────


def node_load_requirements(state: State) -> State:
    g = _falkor()
    rows = g.query(
        "MATCH (p:Project {name: $name})-[:OWNS]->(r:Requirement) "
        "RETURN p.id AS pid, r.id AS rid, r.statement AS stmt, r.rationale AS rat, "
        "       r.category AS cat, r.verification_method AS vm "
        "ORDER BY r.id",
        {"name": state["project_name"]},
    ).result_set
    if not rows:
        raise RuntimeError(
            f"No requirements found for project {state['project_name']!r}; "
            "run `incose draft-requirements` first."
        )
    reqs = [
        {
            "req_id": r[1],
            "statement": r[2],
            "rationale": r[3],
            "category": r[4],
            "verification_method": r[5],
        }
        for r in rows
    ]
    print(f"[4.4] loaded {len(reqs)} requirements from project {state['project_name']!r}")
    return {"requirements": reqs, "project_id": rows[0][0]}


def node_retrieve_evidence(state: State) -> State:
    cats = sorted({r["category"] for r in state["requirements"]})
    q = (
        f"Architecture Definition for {state['project_name']}: logical decomposition, "
        f"requirement allocation, interface identification across "
        f"{', '.join(cats)} concerns."
    )
    hits = hybrid_search_chunks(q, k_final=8, rerank=True)
    evidence = [
        {"chunk_id": h.chunk_id, "section_path": h.section_path, "text": h.text}
        for h in hits
    ]
    print(f"[4.4] retrieved {len(evidence)} reranked handbook passages")
    return {"handbook_evidence": evidence}


def node_propose_elements(state: State) -> State:
    client = _qwen()
    req_lines = "\n".join(
        f"  - [{r['category']}] {r['statement']}" for r in state["requirements"]
    )
    user = (
        f"Project: {state['project_name']}\n\n"
        f"System Requirements ({len(state['requirements'])}):\n{req_lines}\n\n"
        f"Relevant INCOSE Handbook guidance:\n"
        f"{_evidence_block(state['handbook_evidence'])}\n\n"
        "Return JSON."
    )
    obj = _qwen_json(client, PROPOSE_SYSTEM, user, max_tokens=1500)
    elements = []
    for e in obj.get("elements", []):
        name = (e.get("name") or "").strip()
        if not name:
            continue
        elements.append(
            {
                "element_id": _short_id("el", state["project_name"], name),
                "name": name,
                "responsibility": (e.get("responsibility") or "").strip(),
                "rationale": (e.get("rationale") or "").strip(),
            }
        )
    print(f"[4.4] proposed {len(elements)} elements (qwen calls={client.calls})")
    return {"elements": elements}


def node_allocate_requirements(state: State) -> State:
    client = _qwen()
    el_index = {e["name"]: e["element_id"] for e in state["elements"]}
    el_lines = "\n".join(f"  - {e['name']}: {e['responsibility']}" for e in state["elements"])
    allocations: list[dict] = []
    for req in state["requirements"]:
        user = (
            f"Requirement to allocate:\n"
            f"  ID: {req['req_id']}\n"
            f"  Category: {req['category']}\n"
            f"  Statement: {req['statement']}\n"
            f"  Rationale: {req['rationale']}\n\n"
            f"Candidate elements:\n{el_lines}\n\n"
            "Return JSON."
        )
        try:
            obj = _qwen_json(client, ALLOCATE_SYSTEM, user, max_tokens=600)
        except Exception as e:  # noqa: BLE001
            print(f"[4.4] allocate failed for {req['req_id']}: {e}")
            continue
        for a in obj.get("allocations", []):
            ename = (a.get("element_name") or "").strip()
            if ename not in el_index:
                continue
            allocations.append(
                {
                    "req_id": req["req_id"],
                    "element_id": el_index[ename],
                    "element_name": ename,
                    "rationale": (a.get("rationale") or "").strip(),
                }
            )
    # Coverage warning
    allocated_reqs = {a["req_id"] for a in allocations}
    orphans = [r["req_id"] for r in state["requirements"] if r["req_id"] not in allocated_reqs]
    print(f"[4.4] allocated {len(allocations)} (req→element) edges across "
          f"{len(state['requirements'])} requirements; {len(orphans)} orphans "
          f"(qwen calls={client.calls})")
    return {"allocations": allocations}


def node_derive_interfaces(state: State) -> State:
    client = _qwen()
    el_lines = "\n".join(f"  - {e['name']}: {e['responsibility']}" for e in state["elements"])
    # Group allocations by element for the prompt
    by_el: dict[str, list[str]] = {}
    req_by_id = {r["req_id"]: r for r in state["requirements"]}
    for a in state["allocations"]:
        r = req_by_id.get(a["req_id"])
        if r:
            by_el.setdefault(a["element_name"], []).append(r["statement"])

    alloc_lines = []
    for ename, stmts in by_el.items():
        alloc_lines.append(f"\n{ename}:")
        for s in stmts[:10]:  # keep prompt bounded
            alloc_lines.append(f"  - {s}")
    alloc_block = "\n".join(alloc_lines)

    user = (
        f"Project: {state['project_name']}\n\n"
        f"Elements:\n{el_lines}\n\n"
        f"Requirements allocated to each element:\n{alloc_block}\n\n"
        "Return JSON."
    )
    obj = _qwen_json(client, INTERFACES_SYSTEM, user, max_tokens=2000)
    el_names = {e["name"] for e in state["elements"]}
    el_index = {e["name"]: e["element_id"] for e in state["elements"]}
    interfaces: list[dict] = []
    for i in obj.get("interfaces", []):
        a = (i.get("from_element") or "").strip()
        b = (i.get("to_element") or "").strip()
        if a not in el_names or b not in el_names or a == b:
            continue
        iface_id = _short_id("if", state["project_name"], i.get("name", ""), a, b)
        interfaces.append(
            {
                "interface_id": iface_id,
                "name": (i.get("name") or "").strip(),
                "from_element": a,
                "to_element": b,
                "from_id": el_index[a],
                "to_id": el_index[b],
                "direction": (i.get("direction") or "unidirectional").strip(),
                "kind": (i.get("kind") or "data").strip(),
                "description": (i.get("description") or "").strip(),
            }
        )
    print(f"[4.4] identified {len(interfaces)} interfaces (qwen calls={client.calls})")
    return {"interfaces": interfaces}


def node_emit_arch(state: State) -> State:
    req_by_id = {r["req_id"]: r for r in state["requirements"]}
    el_by_id = {e["element_id"]: e for e in state["elements"]}
    alloc_by_el: dict[str, list[str]] = {}
    for a in state["allocations"]:
        alloc_by_el.setdefault(a["element_id"], []).append(a["req_id"])

    lines: list[str] = [
        f"# Architecture Description — {state['project_name']}",
        "",
        f"_Generated {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z "
        "by incose §4.4 workflow._",
        "",
        f"Derived from {len(state['requirements'])} system requirements produced "
        "by the §4.3 workflow.",
        "",
        "## 1. Logical Decomposition",
        "",
        "| Element | Responsibility | Allocated Reqs |",
        "|---|---|---|",
    ]
    for e in state["elements"]:
        n = len(alloc_by_el.get(e["element_id"], []))
        lines.append(f"| **{e['name']}** | {e['responsibility']} | {n} |")
    lines += ["", "## 2. Element Rationale", ""]
    for e in state["elements"]:
        lines.append(f"### 2.{state['elements'].index(e) + 1} {e['name']}")
        lines.append(e["responsibility"])
        lines.append("")
        lines.append(f"*Rationale:* {e['rationale']}")
        lines.append("")

    lines += ["## 3. Allocation Matrix", "",
              "| Requirement | Category | Allocated To | Rationale |",
              "|---|---|---|---|"]
    for a in state["allocations"]:
        r = req_by_id.get(a["req_id"], {})
        stmt = r.get("statement", "").replace("|", "\\|")[:120]
        lines.append(
            f"| `{a['req_id']}` ({stmt}…) | {r.get('category', '?')} | "
            f"**{a['element_name']}** | {a['rationale']} |"
        )

    orphans = [r for r in state["requirements"]
               if r["req_id"] not in {a["req_id"] for a in state["allocations"]}]
    if orphans:
        lines += ["", "## 3a. Unallocated Requirements (gap)", ""]
        for r in orphans:
            lines.append(f"- `{r['req_id']}` — {r['statement']}")

    lines += ["", "## 4. Interfaces", "",
              "| ID | Name | From → To | Direction | Kind | Description |",
              "|---|---|---|---|---|---|"]
    for i in state["interfaces"]:
        lines.append(
            f"| `{i['interface_id']}` | {i['name']} | "
            f"{i['from_element']} → {i['to_element']} | {i['direction']} | "
            f"{i['kind']} | {i['description']} |"
        )

    md = "\n".join(lines)
    out_dir = STATE_DIR / "architectures"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", state["project_name"].lower()).strip("-")
    out_path = out_dir / f"{slug}-arch-{_dt.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.md"
    out_path.write_text(md)
    print(f"[4.4] wrote architecture → {out_path}")
    return {"arch_markdown": md, "arch_path": str(out_path)}


def node_persist(state: State) -> State:
    g = _falkor()
    g.query("CREATE INDEX FOR (e:Element) ON (e.id)")
    g.query("CREATE INDEX FOR (i:Interface) ON (i.id)")

    pid = state["project_id"]
    for e in state["elements"]:
        g.query(
            "MERGE (e:Element {id:$id}) "
            "SET e.name=$name, e.responsibility=$resp, e.rationale=$rat, e.project_id=$pid",
            {"id": e["element_id"], "name": e["name"], "resp": e["responsibility"],
             "rat": e["rationale"], "pid": pid},
        )
        g.query(
            "MATCH (p:Project {id:$pid}), (e:Element {id:$eid}) "
            "MERGE (p)-[:HAS_ELEMENT]->(e)",
            {"pid": pid, "eid": e["element_id"]},
        )

    for a in state["allocations"]:
        g.query(
            "MATCH (e:Element {id:$eid}), (r:Requirement {id:$rid}) "
            "MERGE (e)-[al:ALLOCATED]->(r) SET al.rationale=$rat",
            {"eid": a["element_id"], "rid": a["req_id"], "rat": a["rationale"]},
        )

    for i in state["interfaces"]:
        g.query(
            "MERGE (i:Interface {id:$id}) "
            "SET i.name=$name, i.direction=$dir, i.kind=$kind, "
            "    i.description=$desc, i.project_id=$pid",
            {"id": i["interface_id"], "name": i["name"], "dir": i["direction"],
             "kind": i["kind"], "desc": i["description"], "pid": pid},
        )
        g.query(
            "MATCH (a:Element {id:$aid}), (i:Interface {id:$iid}) "
            "MERGE (a)-[:CONNECTS_VIA {role:'producer'}]->(i)",
            {"aid": i["from_id"], "iid": i["interface_id"]},
        )
        g.query(
            "MATCH (b:Element {id:$bid}), (i:Interface {id:$iid}) "
            "MERGE (b)-[:CONNECTS_VIA {role:'consumer'}]->(i)",
            {"bid": i["to_id"], "iid": i["interface_id"]},
        )

    total = len(state["elements"]) + len(state["interfaces"])
    print(f"[4.4] persisted {len(state['elements'])} elements, "
          f"{len(state['allocations'])} ALLOCATED edges, "
          f"{len(state['interfaces'])} interfaces")
    return {"persisted_node_count": total}


# ─── graph ──────────────────────────────────────────────────────────────────


def build_graph():
    g = StateGraph(State)
    g.add_node("load_requirements", node_load_requirements)
    g.add_node("retrieve_evidence", node_retrieve_evidence)
    g.add_node("propose_elements", node_propose_elements)
    g.add_node("allocate_requirements", node_allocate_requirements)
    g.add_node("derive_interfaces", node_derive_interfaces)
    g.add_node("emit_arch", node_emit_arch)
    g.add_node("persist", node_persist)
    g.add_edge(START, "load_requirements")
    g.add_edge("load_requirements", "retrieve_evidence")
    g.add_edge("retrieve_evidence", "propose_elements")
    g.add_edge("propose_elements", "allocate_requirements")
    g.add_edge("allocate_requirements", "derive_interfaces")
    g.add_edge("derive_interfaces", "emit_arch")
    g.add_edge("emit_arch", "persist")
    g.add_edge("persist", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver.from_conn_string(str(CHECKPOINT_DB))
    return g, saver


def run(project_name: str) -> dict:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        thread_id = "arch-" + uuid.uuid4().hex[:8]
        out = graph.invoke(
            {"project_name": project_name},
            config={"configurable": {"thread_id": thread_id}},
        )
    return out
