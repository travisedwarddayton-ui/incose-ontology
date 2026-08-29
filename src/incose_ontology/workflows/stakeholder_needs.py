"""Engineering Stage 1 — Stakeholder Needs Elicitation.

Extracted from the original monolithic requirements_definition.py.

Inputs:  project_name, mission, scope, stakeholders[]
Outputs: Project, Stakeholder, Need nodes in FalkorDB (+ HAS_STAKEHOLDER,
         HAS_NEED edges); Markdown needs document at
         STATE_DIR/needs/<slug>-<ts>.md.

Downstream graphs (functional_requirements, quality_attributes) read Need
nodes from FalkorDB rather than passing dicts in-process.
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
    ensure_index,
    evidence_block,
    qwen_client_instance,
    qwen_json,
    retrieve_evidence,
    short_id,
)


ELICIT_SYSTEM = """You are a software-engineering analyst running the
Stakeholder Needs elicitation phase.

Given a stakeholder's role and concerns plus extracted guidance from the
software-engineering canon (12-Factor, arc42, ADRs, C4, DDD, Google Eng
Practices), produce 3–7 concrete need statements *from that stakeholder's
perspective*. A need statement says WHAT the stakeholder wants the system to
do or be, NOT how to build it.

Return ONLY a JSON object with key "needs": an array of objects with fields:
  - statement: one-sentence need from the stakeholder's perspective
  - rationale: why this need matters for the stakeholder
  - category: one of [functional, performance, interface, environmental, safety,
                      security, usability, reliability, regulatory, operational]
"""


class Stakeholder(TypedDict):
    name: str
    role: str
    concerns: str


class State(TypedDict, total=False):
    project_name: str
    mission: str
    scope: str
    stakeholders: list[Stakeholder]
    evidence: list[dict]
    needs: list[dict]
    needs_path: str
    persisted_node_count: int


def node_retrieve_evidence(state: State) -> State:
    q = (
        f"Stakeholder needs elicitation for {state['project_name']}: "
        f"{state['mission']}. Scope: {state['scope']}"
    )
    ev = retrieve_evidence(q, k_final=6)
    print(f"[needs] retrieved {len(ev)} reranked passages")
    return {"evidence": ev}


def node_elicit_needs(state: State) -> State:
    client = qwen_client_instance()
    ev_block = evidence_block(state["evidence"], limit=5, max_chars=500)
    needs: list[dict] = []
    for sh in state["stakeholders"]:
        user = (
            f"Project: {state['project_name']}\n"
            f"Mission: {state['mission']}\n"
            f"Scope: {state['scope']}\n\n"
            f"Stakeholder:\n"
            f"  name: {sh['name']}\n"
            f"  role: {sh['role']}\n"
            f"  concerns: {sh['concerns']}\n\n"
            f"Relevant guidance:\n{ev_block}\n\n"
            "Return JSON."
        )
        try:
            obj = qwen_json(client, ELICIT_SYSTEM, user)
        except Exception as e:  # noqa: BLE001
            print(f"[needs] elicit failed for {sh['name']}: {e}")
            continue
        for n in obj.get("needs", []):
            nd_id = short_id("nd", sh["name"], n.get("statement", ""))
            needs.append(
                {
                    "need_id": nd_id,
                    "stakeholder": sh["name"],
                    "stakeholder_role": sh["role"],
                    "statement": (n.get("statement") or "").strip(),
                    "rationale": (n.get("rationale") or "").strip(),
                    "category": (n.get("category") or "").strip(),
                }
            )
    print(f"[needs] elicited {len(needs)} needs across {len(state['stakeholders'])} "
          f"stakeholders (qwen calls={client.calls})")
    return {"needs": needs}


def node_emit_needs_doc(state: State) -> State:
    lines: list[str] = [
        f"# Stakeholder Needs — {state['project_name']}",
        "",
        f"_Generated {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z by stakeholder_needs workflow._",
        "",
        "## 1. Mission", "", state["mission"], "",
        "## 2. Scope", "", state["scope"], "",
        "## 3. Stakeholders & Needs", "",
    ]
    by_sh: dict[str, list[dict]] = {}
    for n in state["needs"]:
        by_sh.setdefault(n["stakeholder"], []).append(n)
    for i, (sh, items) in enumerate(by_sh.items(), start=1):
        role = items[0]["stakeholder_role"]
        lines.append(f"### 3.{i} {sh} — _{role}_")
        for n in items:
            lines.append(f"- **{n['need_id']}** ({n['category']}): {n['statement']}")
            lines.append(f"  - *Rationale:* {n['rationale']}")
        lines.append("")

    md = "\n".join(lines)
    out_dir = STATE_DIR / "needs"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", state["project_name"].lower()).strip("-")
    out_path = out_dir / f"{slug}-{_dt.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.md"
    out_path.write_text(md)
    print(f"[needs] wrote → {out_path}")
    return {"needs_path": str(out_path)}


def node_persist(state: State) -> State:
    g = _falkor()
    for label in ("Project", "Stakeholder", "Need"):
        ensure_index(g, label)

    project_id = short_id("prj", state["project_name"])
    g.query(
        "MERGE (p:Project {id:$id}) SET p.name=$name, p.mission=$mission, p.scope=$scope, p.created_at=$ts",
        {
            "id": project_id, "name": state["project_name"],
            "mission": state["mission"], "scope": state["scope"],
            "ts": _dt.datetime.utcnow().isoformat(),
        },
    )
    for sh in state["stakeholders"]:
        sid = short_id("sh", state["project_name"], sh["name"])
        g.query(
            "MERGE (s:Stakeholder {id:$id}) SET s.name=$name, s.role=$role, s.concerns=$c",
            {"id": sid, "name": sh["name"], "role": sh["role"], "c": sh["concerns"]},
        )
        g.query(
            "MATCH (p:Project {id:$pid}),(s:Stakeholder {id:$sid}) MERGE (p)-[:HAS_STAKEHOLDER]->(s)",
            {"pid": project_id, "sid": sid},
        )

    for n in state["needs"]:
        sid = short_id("sh", state["project_name"], n["stakeholder"])
        g.query(
            "MERGE (nd:Need {id:$id}) SET nd.statement=$stmt, nd.rationale=$rat, "
            "nd.category=$cat, nd.project_id=$pid",
            {"id": n["need_id"], "stmt": n["statement"], "rat": n["rationale"],
             "cat": n["category"], "pid": project_id},
        )
        g.query(
            "MATCH (s:Stakeholder {id:$sid}),(nd:Need {id:$nid}) MERGE (s)-[:HAS_NEED]->(nd)",
            {"sid": sid, "nid": n["need_id"]},
        )
        g.query(
            "MATCH (p:Project {id:$pid}),(nd:Need {id:$nid}) MERGE (p)-[:HAS_NEED]->(nd)",
            {"pid": project_id, "nid": n["need_id"]},
        )

    total = 1 + len(state["stakeholders"]) + len(state["needs"])
    print(f"[needs] persisted {total} nodes")
    return {"persisted_node_count": total}


def build_graph():
    g = StateGraph(State)
    g.add_node("retrieve_evidence", node_retrieve_evidence)
    g.add_node("elicit_needs", node_elicit_needs)
    g.add_node("emit_needs_doc", node_emit_needs_doc)
    g.add_node("persist", node_persist)
    g.add_edge(START, "retrieve_evidence")
    g.add_edge("retrieve_evidence", "elicit_needs")
    g.add_edge("elicit_needs", "emit_needs_doc")
    g.add_edge("emit_needs_doc", "persist")
    g.add_edge("persist", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return g, SqliteSaver.from_conn_string(str(CHECKPOINT_DB))


def run(initial: dict) -> dict:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        return graph.invoke(
            initial,
            config={"configurable": {"thread_id": "needs-" + uuid.uuid4().hex[:8]}},
        )
