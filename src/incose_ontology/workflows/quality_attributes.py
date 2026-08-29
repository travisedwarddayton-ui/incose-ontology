"""Engineering Stage 2b — Quality Attributes (NFR sibling of functional_requirements).

Functions own behaviour. Quality attributes own how-well behaviour must be
performed. Per ISO/IEC 25010 and the architecture-canon, each NFR is anchored
to a *quality scenario* with six parts:

    source · stimulus · environment · artifact · response · response_measure

This is the substrate Qwen can target (response_measure is the test
condition) and the Architecture graph uses for trade studies and SLO budgets.

Pipeline:

    load_needs            ← FalkorDB Need nodes (non-functional categories)
    retrieve_evidence     ← swe_chunks (arc42 NFR + ISO 25010 guidance)
    derive_scenarios      → QualityScenario[] per ISO 25010 attribute
    derive_nfr_shalls     → NFR "shall" statements per scenario + threshold ACs
    validate              → 29148 + measurability check
    emit_qa_spec          → Markdown NFR document
    persist               → QualityScenario + non-functional Requirement nodes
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


SCENARIO_SYSTEM = """You are a software architect deriving quality attribute
scenarios per ISO/IEC 25010 and Bass/Clements/Kazman architecture practice.

Given a project mission + non-functional stakeholder needs + extracted
architecture-canon guidance, produce 5–10 quality attribute scenarios that
together cover the NFR space implied by the needs.

Each scenario MUST have all six parts. The response_measure must be a
*measurable threshold* — a number, a duration, a percentage, a unit.
"average is fast" is not acceptable; "p95 latency ≤ 200ms under 500 RPS"
is acceptable.

ISO 25010 attributes (pick from these, multiple scenarios per attribute OK):
  performance_efficiency, reliability, security, usability,
  compatibility, maintainability, portability, functional_suitability.

Return ONLY a JSON object with key "scenarios": an array of objects with:
  - attribute:         one of the ISO 25010 attribute names above
  - source:            who/what initiates the stimulus (user, downstream system, attacker, …)
  - stimulus:          the event/action that drives the scenario
  - environment:       runtime state (normal / degraded / under-load / offline)
  - artifact:          which part of the system is stimulated (data store, API, UI, …)
  - response:          what the system must do
  - response_measure:  measurable threshold (must include a unit/number)
  - source_need_ids:   array of need_id strings
"""

NFR_SHALL_SYSTEM = """You are a software-engineering analyst deriving
non-functional requirements from a single quality attribute scenario.

Write ONE "shall" statement that captures the response_measure as a testable
threshold. Add 1–2 acceptance criteria in Given/When/Then form where the
Given encodes the environment, the When encodes the stimulus, and the Then
encodes the response_measure as a numeric assertion.

Return ONLY a JSON object with key "requirements": an array of objects with:
  - statement:           "The <system> shall…" — must contain the numeric threshold
  - rationale:           one sentence linking to the scenario and the source needs
  - verification_method: one of [Inspection, Analysis, Demonstration, Test]
  - acceptance_criteria: array of {given, when, then}
"""

VALIDATE_SYSTEM = """You are a requirements quality reviewer applying
ISO/IEC/IEEE 29148 criteria and one additional NFR-specific check:

  measurable_threshold: the requirement contains a numeric threshold with a unit.

Score on:
  necessary, appropriate, unambiguous, complete, singular, feasible, verifiable,
  correct, conforming, measurable_threshold.

Return ONLY a JSON object with key "scores": object mapping criterion → {score 0-1, feedback}.
Top-level "overall": float (0–1), "pass": bool (true iff every criterion ≥ 0.7).
"""


class State(TypedDict, total=False):
    project_name: str
    project_id: str
    needs: list[dict]
    evidence: list[dict]
    scenarios: list[dict]
    requirements: list[dict]
    validations: list[dict]
    qa_path: str
    persisted_node_count: int


NF_CATEGORIES = {
    "performance", "reliability", "security", "usability",
    "interface", "environmental", "safety", "regulatory", "operational",
}


def node_load_needs(state: State) -> State:
    g = _falkor()
    rows = g.query(
        "MATCH (p:Project {name:$name})-[:HAS_NEED]->(nd:Need) "
        "RETURN p.id, nd.id, nd.statement, nd.rationale, nd.category",
        {"name": state["project_name"]},
    ).result_set
    if not rows:
        raise RuntimeError(
            f"No Need nodes for project {state['project_name']!r}; run draft-needs first."
        )
    pid = rows[0][0]
    needs = [
        {"need_id": r[1], "statement": r[2], "rationale": r[3], "category": r[4]}
        for r in rows
    ]
    nf_needs = [n for n in needs if (n["category"] or "").lower() in NF_CATEGORIES]
    if not nf_needs:
        nf_needs = needs  # no NF tagging — derive scenarios from all
    print(f"[qa] loaded {len(needs)} needs ({len(nf_needs)} non-functional)")
    return {"needs": nf_needs, "project_id": pid}


def node_retrieve_evidence(state: State) -> State:
    q = (
        f"Quality attribute scenarios and non-functional requirements for "
        f"{state['project_name']}: ISO 25010 performance reliability security "
        "maintainability portability, measurable thresholds, SLO, error budget."
    )
    ev = retrieve_evidence(q, k_final=8)
    print(f"[qa] retrieved {len(ev)} reranked passages")
    return {"evidence": ev}


def node_derive_scenarios(state: State) -> State:
    client = qwen_client_instance()
    need_lines = "\n".join(
        f"  - {n['need_id']} ({n['category']}): {n['statement']}" for n in state["needs"]
    )
    user = (
        f"Project: {state['project_name']}\n\n"
        f"Non-functional needs:\n{need_lines}\n\n"
        f"Relevant guidance:\n{evidence_block(state['evidence'], limit=6)}\n\n"
        "Return JSON."
    )
    obj = qwen_json(client, SCENARIO_SYSTEM, user, max_tokens=3000)
    scenarios: list[dict] = []
    for s in obj.get("scenarios", []):
        attr = (s.get("attribute") or "").strip()
        rm = (s.get("response_measure") or "").strip()
        if not attr or not rm:
            continue
        sid = short_id("qs", state["project_name"], attr,
                       s.get("stimulus", ""), rm)
        scenarios.append({
            "scenario_id": sid,
            "attribute": attr,
            "source": (s.get("source") or "").strip(),
            "stimulus": (s.get("stimulus") or "").strip(),
            "environment": (s.get("environment") or "normal").strip(),
            "artifact": (s.get("artifact") or "").strip(),
            "response": (s.get("response") or "").strip(),
            "response_measure": rm,
            "source_need_ids": [
                n for n in (s.get("source_need_ids") or []) if isinstance(n, str)
            ],
        })
    print(f"[qa] derived {len(scenarios)} quality scenarios "
          f"(qwen calls={client.calls})")
    return {"scenarios": scenarios}


def _scenario_block(s: dict) -> str:
    return (
        f"  attribute: {s['attribute']}\n"
        f"  source: {s['source']}\n"
        f"  stimulus: {s['stimulus']}\n"
        f"  environment: {s['environment']}\n"
        f"  artifact: {s['artifact']}\n"
        f"  response: {s['response']}\n"
        f"  response_measure: {s['response_measure']}"
    )


def node_derive_nfr_shalls(state: State) -> State:
    client = qwen_client_instance()
    reqs: list[dict] = []
    for s in state["scenarios"]:
        user = f"Quality attribute scenario:\n{_scenario_block(s)}\n\nReturn JSON."
        try:
            obj = qwen_json(client, NFR_SHALL_SYSTEM, user, max_tokens=900)
        except Exception as e:  # noqa: BLE001
            print(f"[qa] NFR derivation failed for {s['scenario_id']}: {e}")
            continue
        for r in obj.get("requirements", []):
            stmt = (r.get("statement") or "").strip()
            if not stmt:
                continue
            req_id = short_id("NFR", s["scenario_id"], stmt)
            acs = []
            for k, ac in enumerate(r.get("acceptance_criteria", []) or []):
                ac_id = short_id("AC", req_id, str(k))
                acs.append({
                    "ac_id": ac_id,
                    "given": (ac.get("given") or "").strip(),
                    "when": (ac.get("when") or "").strip(),
                    "then": (ac.get("then") or "").strip(),
                })
            reqs.append({
                "req_id": req_id,
                "scenario_id": s["scenario_id"],
                "attribute": s["attribute"],
                "statement": stmt,
                "rationale": (r.get("rationale") or "").strip(),
                "verification_method": (r.get("verification_method") or "Test").strip(),
                "acceptance_criteria": acs,
                "source_need_ids": s["source_need_ids"],
                "evidence_chunk_ids": [p["chunk_id"] for p in state["evidence"][:3]],
            })
    print(f"[qa] derived {len(reqs)} NFRs (qwen calls={client.calls})")
    return {"requirements": reqs}


def node_validate(state: State) -> State:
    client = qwen_client_instance()
    sc_by_id = {s["scenario_id"]: s for s in state["scenarios"]}
    validations: list[dict] = []
    for r in state["requirements"]:
        s = sc_by_id.get(r["scenario_id"], {})
        ac_lines = "\n".join(
            f"  - GIVEN {ac['given']} WHEN {ac['when']} THEN {ac['then']}"
            for ac in r["acceptance_criteria"]
        )
        user = (
            f"NFR: {r['statement']}\n"
            f"Rationale: {r['rationale']}\n"
            f"Verification: {r['verification_method']}\n\n"
            f"Bound to scenario ({r['attribute']}):\n"
            f"{_scenario_block(s) if s else '(missing)'}\n\n"
            f"Acceptance criteria:\n{ac_lines or '(none)'}\n\nReturn JSON."
        )
        try:
            obj = qwen_json(client, VALIDATE_SYSTEM, user, max_tokens=900)
        except Exception as e:  # noqa: BLE001
            print(f"[qa] validate failed for {r['req_id']}: {e}")
            continue
        validations.append({
            "req_id": r["req_id"],
            "scores": obj.get("scores", {}),
            "overall": float(obj.get("overall", 0.0) or 0.0),
            "pass": bool(obj.get("pass", False)),
        })
    n_pass = sum(1 for v in validations if v["pass"])
    print(f"[qa] validated {len(validations)} NFRs ({n_pass} pass) "
          f"(qwen calls={client.calls})")
    return {"validations": validations}


def node_emit_qa_spec(state: State) -> State:
    val_by_req = {v["req_id"]: v for v in state["validations"]}
    reqs_by_sc: dict[str, list[dict]] = {}
    for r in state["requirements"]:
        reqs_by_sc.setdefault(r["scenario_id"], []).append(r)

    lines: list[str] = [
        f"# Quality Attribute Scenarios & NFRs — {state['project_name']}",
        "",
        f"_Generated {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z "
        "by quality_attributes workflow._",
        "",
        f"- {len(state['scenarios'])} scenarios across "
        f"{len({s['attribute'] for s in state['scenarios']})} ISO 25010 attributes",
        f"- {len(state['requirements'])} NFRs "
        f"({sum(1 for v in state['validations'] if v['pass'])} pass 29148+threshold checks)",
        "",
        "## 1. Quality Scenarios",
        "",
        "| ID | Attribute | Stimulus | Environment | Response Measure |",
        "|---|---|---|---|---|",
    ]
    for s in state["scenarios"]:
        lines.append(
            f"| `{s['scenario_id']}` | {s['attribute']} | "
            f"{s['stimulus'][:60]} | {s['environment']} | **{s['response_measure']}** |"
        )

    lines += ["", "## 2. Scenario Detail & NFRs", ""]
    for s in state["scenarios"]:
        lines.append(f"### 2.{state['scenarios'].index(s) + 1} {s['attribute']}  `{s['scenario_id']}`")
        lines.append("")
        lines.append(f"- **Source:** {s['source']}")
        lines.append(f"- **Stimulus:** {s['stimulus']}")
        lines.append(f"- **Environment:** {s['environment']}")
        lines.append(f"- **Artifact:** {s['artifact']}")
        lines.append(f"- **Response:** {s['response']}")
        lines.append(f"- **Response measure:** **{s['response_measure']}**")
        lines.append("")
        for r in reqs_by_sc.get(s["scenario_id"], []):
            v = val_by_req.get(r["req_id"], {})
            qual = f"{v.get('overall', 0):.2f}" if v else "—"
            passed = "✓" if v.get("pass") else ("✗" if v else "—")
            lines.append(
                f"- `{r['req_id']}` ({r['verification_method']}, "
                f"quality {qual} {passed}) — {r['statement']}"
            )
            for ac in r["acceptance_criteria"]:
                lines.append(
                    f"    - **AC** `{ac['ac_id']}`: "
                    f"GIVEN {ac['given']} **WHEN** {ac['when']} **THEN** {ac['then']}"
                )
        lines.append("")

    md = "\n".join(lines)
    out_dir = STATE_DIR / "quality_attributes"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", state["project_name"].lower()).strip("-")
    out_path = out_dir / f"{slug}-qa-{_dt.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.md"
    out_path.write_text(md)
    print(f"[qa] wrote → {out_path}")
    return {"qa_path": str(out_path)}


def node_persist(state: State) -> State:
    g = _falkor()
    for label in ("QualityScenario", "Requirement", "AcceptanceCriterion"):
        ensure_index(g, label)

    pid = state["project_id"]
    for s in state["scenarios"]:
        g.query(
            "MERGE (qs:QualityScenario {id:$id}) SET qs.attribute=$attr, "
            "qs.source=$src, qs.stimulus=$stim, qs.environment=$env, "
            "qs.artifact=$art, qs.response=$resp, qs.response_measure=$rm, "
            "qs.project_id=$pid",
            {"id": s["scenario_id"], "attr": s["attribute"], "src": s["source"],
             "stim": s["stimulus"], "env": s["environment"], "art": s["artifact"],
             "resp": s["response"], "rm": s["response_measure"], "pid": pid},
        )
        g.query(
            "MATCH (p:Project {id:$pid}),(qs:QualityScenario {id:$sid}) "
            "MERGE (p)-[:HAS_QUALITY_SCENARIO]->(qs)",
            {"pid": pid, "sid": s["scenario_id"]},
        )
        for nid in s["source_need_ids"]:
            g.query(
                "MATCH (nd:Need {id:$nid}),(qs:QualityScenario {id:$sid}) "
                "MERGE (nd)-[:DRIVES]->(qs)",
                {"nid": nid, "sid": s["scenario_id"]},
            )

    val_by_req = {v["req_id"]: v for v in state["validations"]}
    for r in state["requirements"]:
        v = val_by_req.get(r["req_id"], {})
        g.query(
            "MERGE (rq:Requirement {id:$id}) SET rq.statement=$stmt, "
            "rq.rationale=$rat, rq.category=$attr, "
            "rq.verification_method=$vm, rq.quality_overall=$q, "
            "rq.passes_quality=$pass, rq.is_nfr=true, rq.project_id=$pid",
            {"id": r["req_id"], "stmt": r["statement"], "rat": r["rationale"],
             "attr": r["attribute"], "vm": r["verification_method"],
             "q": float(v.get("overall", 0.0)),
             "pass": bool(v.get("pass", False)), "pid": pid},
        )
        g.query(
            "MATCH (qs:QualityScenario {id:$sid}),(rq:Requirement {id:$rid}) "
            "MERGE (qs)-[:SPECIFIED_BY]->(rq)",
            {"sid": r["scenario_id"], "rid": r["req_id"]},
        )
        g.query(
            "MATCH (p:Project {id:$pid}),(rq:Requirement {id:$rid}) "
            "MERGE (p)-[:OWNS]->(rq)",
            {"pid": pid, "rid": r["req_id"]},
        )
        for ac in r["acceptance_criteria"]:
            g.query(
                "MERGE (a:AcceptanceCriterion {id:$id}) SET a.given=$g, a.when=$w, a.then=$t",
                {"id": ac["ac_id"], "g": ac["given"], "w": ac["when"], "t": ac["then"]},
            )
            g.query(
                "MATCH (rq:Requirement {id:$rid}),(a:AcceptanceCriterion {id:$aid}) "
                "MERGE (rq)-[:VERIFIED_BY]->(a)",
                {"rid": r["req_id"], "aid": ac["ac_id"]},
            )
        for cid in r["evidence_chunk_ids"]:
            g.query(
                "MATCH (rq:Requirement {id:$rid}),(k:Chunk {id:$cid}) "
                "MERGE (rq)-[:CITES]->(k)",
                {"rid": r["req_id"], "cid": cid},
            )

    n = (len(state["scenarios"]) + len(state["requirements"])
         + sum(len(r["acceptance_criteria"]) for r in state["requirements"]))
    print(f"[qa] persisted ~{n} nodes (scenarios + NFRs + ACs)")
    return {"persisted_node_count": n}


def build_graph():
    g = StateGraph(State)
    g.add_node("load_needs", node_load_needs)
    g.add_node("retrieve_evidence", node_retrieve_evidence)
    g.add_node("derive_scenarios", node_derive_scenarios)
    g.add_node("derive_nfr_shalls", node_derive_nfr_shalls)
    g.add_node("validate", node_validate)
    g.add_node("emit_qa_spec", node_emit_qa_spec)
    g.add_node("persist", node_persist)
    g.add_edge(START, "load_needs")
    g.add_edge("load_needs", "retrieve_evidence")
    g.add_edge("retrieve_evidence", "derive_scenarios")
    g.add_edge("derive_scenarios", "derive_nfr_shalls")
    g.add_edge("derive_nfr_shalls", "validate")
    g.add_edge("validate", "emit_qa_spec")
    g.add_edge("emit_qa_spec", "persist")
    g.add_edge("persist", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return g, SqliteSaver.from_conn_string(str(CHECKPOINT_DB))


def run(project_name: str) -> dict:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        return graph.invoke(
            {"project_name": project_name},
            config={"configurable": {"thread_id": "qa-" + uuid.uuid4().hex[:8]}},
        )
