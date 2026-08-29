"""INCOSE §4.3 Requirements Definition — LangGraph workflow.

Verb layer over the noun-layer ontology. Takes a project spec (mission +
stakeholders + scope), pulls structural template from FalkorDB and textual
guidance via hybrid+rerank retrieval, and produces:

  needs[] → requirements[] → validations[]

…then emits a Markdown Requirements Specification and persists the whole
artefact set back into FalkorDB as traceable graph nodes.

State is checkpointed to SQLite so re-running a failed project resumes mid-flight.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from ..config import CHECKPOINT_DB, STATE_DIR
from ..graph_falkor import _falkor
from ..hybrid import hybrid_search_chunks

import qwen_client  # type: ignore[import-not-found]


# ─── prompts ────────────────────────────────────────────────────────────────

ELICIT_SYSTEM = """You are an INCOSE-trained systems engineer running the
Stakeholder Needs and Requirements Definition process.

Given a stakeholder's role and concerns plus extracted guidance from the
INCOSE Handbook, produce 3–7 concrete need statements *from that stakeholder's
perspective*. A need statement says WHAT the stakeholder wants the system to
do or be, NOT how to build it.

Return ONLY a JSON object with key "needs": an array of objects with fields:
  - statement: one-sentence need from the stakeholder's perspective
  - rationale: why this need matters for the stakeholder
  - category: one of [functional, performance, interface, environmental, safety,
                      security, usability, reliability, regulatory, operational]
"""

DERIVE_SYSTEM = """You are an INCOSE-trained systems engineer running the
System Requirements Definition process (handbook §4.3).

Given a single stakeholder need plus extracted handbook guidance, derive 1–3
*system requirements* that, if met, would satisfy the need. Each requirement must:
  - use "shall"
  - be testable (state observable behaviour, measurable bounds)
  - be singular (one requirement per statement, no compound "and"/"or")
  - avoid implementation detail (say WHAT, not HOW)

Return ONLY a JSON object with key "requirements": an array of objects with:
  - statement: the "The <system> shall…" sentence
  - rationale: why this requirement derives from the need
  - category: one of [functional, performance, interface, environmental, safety,
                      security, usability, reliability, regulatory, operational]
  - verification_method: one of [Inspection, Analysis, Demonstration, Test]
"""

VALIDATE_SYSTEM = """You are an INCOSE-trained requirements quality reviewer
applying the ISO/IEC/IEEE 29148 quality criteria.

Score the given requirement on each criterion 0–1, with one-line feedback per
criterion. Criteria:
  necessary, appropriate, unambiguous, complete, singular, feasible, verifiable,
  correct, conforming.

Return ONLY a JSON object with key "scores": an object whose keys are the
criteria above, each mapping to {"score": float (0–1), "feedback": "…"}.
Add a top-level "overall": float (0–1) and "pass": bool (true iff every
criterion ≥ 0.7).
"""


# ─── state ──────────────────────────────────────────────────────────────────


class Stakeholder(TypedDict):
    name: str
    role: str
    concerns: str


class State(TypedDict, total=False):
    # input
    project_name: str
    mission: str
    scope: str
    stakeholders: list[Stakeholder]
    # retrieved context
    process_template: dict
    handbook_evidence: list[dict]
    # derived
    needs: list[dict]
    requirements: list[dict]
    validations: list[dict]
    # output
    spec_markdown: str
    spec_path: str
    persisted_node_count: int


# ─── helpers ────────────────────────────────────────────────────────────────


def _short_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
    return f"{prefix}_{h}"


def _qwen() -> "qwen_client.QwenClient":
    return qwen_client.QwenClient()


def _evidence_block(passages: list[dict], limit: int = 6, max_chars: int = 600) -> str:
    out = []
    for p in passages[:limit]:
        body = p["text"][:max_chars].replace("\n", " ")
        out.append(f"- [{p['section_path']}] {body}")
    return "\n".join(out)


def _qwen_json(client, system: str, user: str, max_tokens: int = 1024) -> dict:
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
        # last-resort: strip code fences
        cleaned = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
        return json.loads(cleaned)


# ─── nodes ──────────────────────────────────────────────────────────────────


def node_retrieve_template(state: State) -> State:
    """Pull the §4.3 process structural skeleton from FalkorDB."""
    g = _falkor()
    rows = g.query(
        "MATCH (p:Process) WHERE toLower(p.name) CONTAINS 'requirement' "
        "OPTIONAL MATCH (p)-[:CO_OCCURS_WITH]-(a:Artifact) "
        "OPTIONAL MATCH (p)-[:CO_OCCURS_WITH]-(m:Method) "
        "OPTIONAL MATCH (p)-[:CO_OCCURS_WITH]-(s:Standard) "
        "RETURN p.name AS process, "
        "       collect(DISTINCT a.name)[..10] AS artifacts, "
        "       collect(DISTINCT m.name)[..10] AS methods, "
        "       collect(DISTINCT s.name)[..10] AS standards "
        "LIMIT 5"
    ).result_set
    template = {
        "processes": [r[0] for r in rows],
        "artifacts": sorted({a for r in rows for a in (r[1] or []) if a}),
        "methods": sorted({m for r in rows for m in (r[2] or []) if m}),
        "standards": sorted({s for r in rows for s in (r[3] or []) if s}),
    }
    print(f"[4.3] template: {len(template['processes'])} processes, "
          f"{len(template['artifacts'])} artifacts, {len(template['methods'])} methods, "
          f"{len(template['standards'])} standards")
    return {"process_template": template}


def node_retrieve_evidence(state: State) -> State:
    """Hybrid+rerank handbook passages anchored on project mission + scope."""
    q = (
        f"System Requirements Definition for {state['project_name']}: "
        f"{state['mission']}. Scope: {state['scope']}"
    )
    hits = hybrid_search_chunks(q, k_final=8, rerank=True)
    evidence = [
        {"chunk_id": h.chunk_id, "section_path": h.section_path, "text": h.text}
        for h in hits
    ]
    print(f"[4.3] retrieved {len(evidence)} reranked handbook passages")
    return {"handbook_evidence": evidence}


def node_elicit_needs(state: State) -> State:
    client = _qwen()
    evidence_block = _evidence_block(state["handbook_evidence"], limit=5, max_chars=500)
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
            f"Relevant INCOSE Handbook guidance:\n{evidence_block}\n\n"
            "Return JSON."
        )
        try:
            obj = _qwen_json(client, ELICIT_SYSTEM, user)
        except Exception as e:  # noqa: BLE001
            print(f"[4.3] elicit failed for {sh['name']}: {e}")
            continue
        for n in obj.get("needs", []):
            need_id = _short_id("nd", sh["name"], n.get("statement", ""))
            needs.append(
                {
                    "need_id": need_id,
                    "stakeholder": sh["name"],
                    "stakeholder_role": sh["role"],
                    "statement": n.get("statement", "").strip(),
                    "rationale": n.get("rationale", "").strip(),
                    "category": n.get("category", "").strip(),
                }
            )
    print(f"[4.3] elicited {len(needs)} needs across {len(state['stakeholders'])} stakeholders "
          f"(qwen calls={client.calls})")
    return {"needs": needs}


def node_derive_requirements(state: State) -> State:
    client = _qwen()
    evidence_block = _evidence_block(state["handbook_evidence"], limit=6, max_chars=500)
    reqs: list[dict] = []
    for need in state["needs"]:
        user = (
            f"Project: {state['project_name']}\n"
            f"Mission: {state['mission']}\n\n"
            f"Stakeholder Need (category={need['category']}):\n"
            f"  Stakeholder: {need['stakeholder']} ({need['stakeholder_role']})\n"
            f"  Statement: {need['statement']}\n"
            f"  Rationale: {need['rationale']}\n\n"
            f"Relevant INCOSE Handbook guidance:\n{evidence_block}\n\n"
            "Return JSON."
        )
        try:
            obj = _qwen_json(client, DERIVE_SYSTEM, user)
        except Exception as e:  # noqa: BLE001
            print(f"[4.3] derive failed for need {need['need_id']}: {e}")
            continue
        for r in obj.get("requirements", []):
            req_id = _short_id("REQ", need["need_id"], r.get("statement", ""))
            reqs.append(
                {
                    "req_id": req_id,
                    "source_need_id": need["need_id"],
                    "statement": r.get("statement", "").strip(),
                    "rationale": r.get("rationale", "").strip(),
                    "category": r.get("category", need["category"]).strip(),
                    "verification_method": r.get("verification_method", "Analysis").strip(),
                    "evidence_chunk_ids": [p["chunk_id"] for p in state["handbook_evidence"][:4]],
                }
            )
    print(f"[4.3] derived {len(reqs)} requirements (qwen calls={client.calls})")
    return {"requirements": reqs}


def node_validate(state: State) -> State:
    client = _qwen()
    validations: list[dict] = []
    for req in state["requirements"]:
        user = (
            f"Requirement to score:\n  {req['statement']}\n\n"
            f"Rationale: {req['rationale']}\n"
            f"Category: {req['category']}\n"
            f"Verification method: {req['verification_method']}\n\n"
            "Return JSON."
        )
        try:
            obj = _qwen_json(client, VALIDATE_SYSTEM, user, max_tokens=900)
        except Exception as e:  # noqa: BLE001
            print(f"[4.3] validate failed for {req['req_id']}: {e}")
            continue
        validations.append(
            {
                "req_id": req["req_id"],
                "scores": obj.get("scores", {}),
                "overall": float(obj.get("overall", 0.0) or 0.0),
                "pass": bool(obj.get("pass", False)),
            }
        )
    n_pass = sum(1 for v in validations if v["pass"])
    print(f"[4.3] validated {len(validations)} requirements ({n_pass} pass) "
          f"(qwen calls={client.calls})")
    return {"validations": validations}


def node_emit_spec(state: State) -> State:
    val_by_req = {v["req_id"]: v for v in state["validations"]}
    lines: list[str] = [
        f"# Requirements Specification — {state['project_name']}",
        "",
        f"_Generated {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z by incose §4.3 workflow._",
        "",
        "## 1. Mission",
        "",
        state["mission"],
        "",
        "## 2. Scope",
        "",
        state["scope"],
        "",
        "## 3. Stakeholders & Elicited Needs",
        "",
    ]
    by_sh: dict[str, list[dict]] = {}
    for n in state["needs"]:
        by_sh.setdefault(n["stakeholder"], []).append(n)
    for sh, items in by_sh.items():
        role = items[0]["stakeholder_role"]
        lines.append(f"### 3.{list(by_sh).index(sh) + 1} {sh} — _{role}_")
        for n in items:
            lines.append(f"- **{n['need_id']}** ({n['category']}): {n['statement']}")
            lines.append(f"  - *Rationale:* {n['rationale']}")
        lines.append("")

    lines += ["## 4. System Requirements", "",
              "| ID | Category | Statement | Verification | Quality | Pass |",
              "|---|---|---|---|---|---|"]
    for r in state["requirements"]:
        v = val_by_req.get(r["req_id"], {})
        qual = f"{v.get('overall', 0):.2f}" if v else "—"
        passed = "✓" if v.get("pass") else ("✗" if v else "—")
        statement = r["statement"].replace("|", "\\|")
        lines.append(
            f"| {r['req_id']} | {r['category']} | {statement} | {r['verification_method']} | {qual} | {passed} |"
        )
    lines += ["", "## 5. Traceability", "",
              "| Requirement | Derives From Need | Stakeholder |",
              "|---|---|---|"]
    need_by_id = {n["need_id"]: n for n in state["needs"]}
    for r in state["requirements"]:
        n = need_by_id.get(r["source_need_id"], {})
        lines.append(
            f"| {r['req_id']} | {r['source_need_id']} | {n.get('stakeholder', '?')} |"
        )

    if any(not v["pass"] for v in state["validations"]):
        lines += ["", "## 6. Quality Issues", ""]
        for v in state["validations"]:
            if v["pass"]:
                continue
            lines.append(f"### {v['req_id']} (overall {v['overall']:.2f})")
            for crit, body in (v.get("scores") or {}).items():
                if isinstance(body, dict) and body.get("score", 1.0) < 0.7:
                    lines.append(f"- **{crit}** ({body.get('score', 0):.2f}): {body.get('feedback', '')}")
            lines.append("")

    md = "\n".join(lines)
    out_dir = STATE_DIR / "specs"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", state["project_name"].lower()).strip("-")
    out_path = out_dir / f"{slug}-{_dt.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.md"
    out_path.write_text(md)
    print(f"[4.3] wrote spec → {out_path}")
    return {"spec_markdown": md, "spec_path": str(out_path)}


def node_persist(state: State) -> State:
    g = _falkor()
    g.query("CREATE INDEX FOR (n:Project) ON (n.id)")
    g.query("CREATE INDEX FOR (n:Stakeholder) ON (n.id)")
    g.query("CREATE INDEX FOR (n:Need) ON (n.id)")
    g.query("CREATE INDEX FOR (n:Requirement) ON (n.id)")

    project_id = _short_id("prj", state["project_name"])
    g.query(
        "MERGE (p:Project {id: $id}) SET p.name=$name, p.mission=$mission, p.scope=$scope, p.created_at=$ts",
        {
            "id": project_id,
            "name": state["project_name"],
            "mission": state["mission"],
            "scope": state["scope"],
            "ts": _dt.datetime.utcnow().isoformat(),
        },
    )
    # Stakeholders
    for sh in state["stakeholders"]:
        sh_id = _short_id("sh", state["project_name"], sh["name"])
        g.query(
            "MERGE (s:Stakeholder {id: $id}) SET s.name=$name, s.role=$role, s.concerns=$c",
            {"id": sh_id, "name": sh["name"], "role": sh["role"], "c": sh["concerns"]},
        )
        g.query(
            "MATCH (p:Project {id:$pid}), (s:Stakeholder {id:$sid}) MERGE (p)-[:HAS_STAKEHOLDER]->(s)",
            {"pid": project_id, "sid": sh_id},
        )

    # Needs + edges
    for n in state["needs"]:
        sh_id = _short_id("sh", state["project_name"], n["stakeholder"])
        g.query(
            "MERGE (nd:Need {id:$id}) SET nd.statement=$stmt, nd.rationale=$rat, nd.category=$cat",
            {"id": n["need_id"], "stmt": n["statement"], "rat": n["rationale"], "cat": n["category"]},
        )
        g.query(
            "MATCH (s:Stakeholder {id:$sid}), (nd:Need {id:$nid}) MERGE (s)-[:HAS_NEED]->(nd)",
            {"sid": sh_id, "nid": n["need_id"]},
        )

    # Requirements + edges
    val_by_req = {v["req_id"]: v for v in state["validations"]}
    for r in state["requirements"]:
        v = val_by_req.get(r["req_id"], {})
        g.query(
            "MERGE (rq:Requirement {id:$id}) "
            "SET rq.statement=$stmt, rq.rationale=$rat, rq.category=$cat, "
            "    rq.verification_method=$vm, rq.quality_overall=$q, rq.passes_quality=$pass",
            {
                "id": r["req_id"],
                "stmt": r["statement"],
                "rat": r["rationale"],
                "cat": r["category"],
                "vm": r["verification_method"],
                "q": float(v.get("overall", 0.0)),
                "pass": bool(v.get("pass", False)),
            },
        )
        g.query(
            "MATCH (nd:Need {id:$nid}), (rq:Requirement {id:$rid}) MERGE (nd)-[:DERIVES]->(rq)",
            {"nid": r["source_need_id"], "rid": r["req_id"]},
        )
        g.query(
            "MATCH (p:Project {id:$pid}), (rq:Requirement {id:$rid}) MERGE (p)-[:OWNS]->(rq)",
            {"pid": project_id, "rid": r["req_id"]},
        )
        # Traceability to handbook chunks (CITES)
        for cid in r["evidence_chunk_ids"]:
            g.query(
                "MATCH (rq:Requirement {id:$rid}), (k:Chunk {id:$cid}) MERGE (rq)-[:CITES]->(k)",
                {"rid": r["req_id"], "cid": cid},
            )

    total = 1 + len(state["stakeholders"]) + len(state["needs"]) + len(state["requirements"])
    print(f"[4.3] persisted {total} nodes (project/stakeholders/needs/requirements) + traceability edges")
    return {"persisted_node_count": total}


# ─── graph ──────────────────────────────────────────────────────────────────


def build_graph():
    g = StateGraph(State)
    g.add_node("retrieve_template", node_retrieve_template)
    g.add_node("retrieve_evidence", node_retrieve_evidence)
    g.add_node("elicit_needs", node_elicit_needs)
    g.add_node("derive_requirements", node_derive_requirements)
    g.add_node("validate", node_validate)
    g.add_node("emit_spec", node_emit_spec)
    g.add_node("persist", node_persist)
    g.add_edge(START, "retrieve_template")
    g.add_edge("retrieve_template", "retrieve_evidence")
    g.add_edge("retrieve_evidence", "elicit_needs")
    g.add_edge("elicit_needs", "derive_requirements")
    g.add_edge("derive_requirements", "validate")
    g.add_edge("validate", "emit_spec")
    g.add_edge("emit_spec", "persist")
    g.add_edge("persist", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver.from_conn_string(str(CHECKPOINT_DB))
    return g, saver


def run(initial: dict) -> dict:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        thread_id = "req-" + uuid.uuid4().hex[:8]
        out = graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})
    return out
