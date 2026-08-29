"""Engineering Stage 2 — Functional Requirements (function-decomposition-first).

Per [[feedback-se-substance-not-shape]] this graph does NOT emit shall-statements
as the primary artefact. It treats the *function* — a transformation with
typed inputs, typed outputs, a trigger, preconditions and postconditions — as
the first-class engineering object. Shall-statements and Given/When/Then
acceptance criteria are bound to functions, not floated in a flat list.

Pipeline:

    load_needs            ← FalkorDB: Need nodes for the project
    retrieve_evidence     ← swe_chunks (12factor / arc42 / c4 / ddd / google-eng)
    decompose_functions   → F1..Fn each with {inputs, outputs, trigger, pre, post}
    analyse_flow          → producer/consumer edges between functions; orphans;
                            boundary functions (inputs from outside / outputs to outside)
    refine_decomposition  → patches: split fat functions, merge thin ones, fix orphans
    derive_shalls         → 1..3 functional requirements per function + Given/When/Then ACs
    validate              → IEEE 29148 + completeness checks
    emit_fr_spec          → Markdown spec
    persist               → Function / DataItem / Trigger / FunctionalRequirement /
                            AcceptanceCriterion nodes; DECOMPOSES_TO, HAS_INPUT,
                            PRODUCES, TRIGGERED_BY, SPECIFIED_BY, VERIFIED_BY,
                            CONSUMES_FROM (function→function via DataItem) edges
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


# ─── prompts ────────────────────────────────────────────────────────────────

DECOMPOSE_SYSTEM = """You are a software-engineering analyst running
functional decomposition.

Given a project's mission, scope, and the *functional* stakeholder needs,
produce a flat decomposition into 6–14 SYSTEM FUNCTIONS. A function is a
single-purpose transformation of inputs into outputs. It is NOT a component,
NOT a layer, NOT a UI surface — it is a verb-phrase capability the system
performs.

Each function must be expressible as a contract:
  - inputs[]:  what flows INTO the function (data items, events, signals)
  - outputs[]: what the function PRODUCES
  - trigger:   what initiates the function (event | schedule | command | state-change)
  - precondition:  the system state required for this function to run
  - postcondition: the system state guaranteed after this function runs

Do not duplicate needs as functions. Do not invent CRUD on imaginary tables.
Stay technology-neutral (no "REST endpoint", no specific DB). Cover the full
end-to-end behaviour implied by the needs — every functional need must be
realisable by some combination of these functions.

Return ONLY a JSON object with key "functions": an array of objects with:
  - name:             imperative verb phrase, e.g. "Validate Submitted Document"
  - purpose:          one sentence, what this function accomplishes
  - inputs:           array of {name, type, source} — source is "external" or another function's output name or "system_state"
  - outputs:          array of {name, type, sink}   — sink is "external" or another function's input name or "system_state"
  - trigger:          {kind: one of [event, schedule, command, state-change], description: one phrase}
  - precondition:     one sentence
  - postcondition:    one sentence
  - source_need_ids:  array of need_id strings this function helps satisfy
"""

FLOW_SYSTEM = """You are a software-engineering analyst reviewing a functional
decomposition for flow integrity.

Given a function catalog, identify:
  1. orphan_inputs:  inputs declared by any function where source != "external"
                     and no other function produces a matching output name.
  2. orphan_outputs: outputs declared by any function where sink != "external"
                     and no other function consumes a matching input name.
  3. boundary_functions: functions with at least one input source="external" OR
                         at least one output sink="external".
  4. dependencies:   edges (producer_function_name, consumer_function_name,
                     data_item_name) where producer's output name matches a
                     non-external input on the consumer.

Be deterministic and exhaustive. Do not invent matches that aren't there.

Return ONLY a JSON object with keys:
  "orphan_inputs":   [{function, input_name, declared_source}]
  "orphan_outputs":  [{function, output_name, declared_sink}]
  "boundary_functions": [function_name, ...]
  "dependencies":    [{producer, consumer, data_item}]
"""

REFINE_SYSTEM = """You are a software-engineering analyst patching a functional
decomposition that has flow problems.

Given the function catalog and a list of orphan inputs/outputs, propose
*minimal* patches:
  - "add_function": when an orphan input requires a new producer function
                    (or an orphan output requires a new consumer function).
                    Only do this if the gap is genuinely a missing capability.
  - "rewire_input":  when the orphan input was mis-labelled — the data is
                     actually external, or already produced under a different name.
  - "rewire_output": symmetric.
  - "delete_function": when a function is redundant or covered by others.

Do not touch functions that aren't implicated. Be conservative — prefer rewiring
over adding new functions.

Return ONLY a JSON object with key "patches": an array of objects with:
  - op:         one of [add_function, rewire_input, rewire_output, delete_function]
  - function:   target function name
  - reason:     one sentence
  - new_function: object matching the decompose schema (only when op="add_function")
  - input_name: only for rewire_input
  - output_name: only for rewire_output
  - new_source: only for rewire_input
  - new_sink:   only for rewire_output
"""

SHALL_SYSTEM = """You are a software-engineering analyst deriving functional
requirements from a single system function.

Given the function's contract (inputs/outputs/trigger/pre/post), write 1–3
testable functional requirements. Each requirement must:
  - use "shall"
  - bind to the function's behaviour (use the function's name in the subject)
  - be singular (no compound "and"/"or")
  - say WHAT, not HOW (no specific tech)
  - be observable from inputs and outputs

For each requirement, attach 1–2 acceptance criteria in Given/When/Then form
that a test author could turn into a test case using only the inputs and
outputs declared in the contract.

Return ONLY a JSON object with key "requirements": an array of objects with:
  - statement:           the "The <system> shall…" sentence
  - rationale:           one sentence linking to function purpose / source need
  - verification_method: one of [Inspection, Analysis, Demonstration, Test]
  - acceptance_criteria: array of {given, when, then} objects
"""

VALIDATE_SYSTEM = """You are a requirements quality reviewer applying
ISO/IEC/IEEE 29148 criteria, but informed by the function contract the
requirement is bound to.

Score the requirement on:
  necessary, appropriate, unambiguous, complete, singular, feasible, verifiable,
  correct, conforming.

Add two SE-substance checks:
  - traceable_to_function:  is the requirement clearly about the named function
                            and uses only its declared inputs/outputs?
  - acceptance_executable:  could a test author write a test case from the ACs
                            using only the function contract?

Return ONLY a JSON object with key "scores": object mapping criterion → {score 0-1, feedback}.
Top-level "overall": float (0–1), "pass": bool (true iff every criterion ≥ 0.7).
"""


# ─── state ──────────────────────────────────────────────────────────────────


class State(TypedDict, total=False):
    project_name: str
    project_id: str
    needs: list[dict]
    evidence: list[dict]
    functions: list[dict]           # F1..Fn with contracts
    flow: dict                      # orphans, dependencies, boundaries
    patches: list[dict]             # refinement patches
    requirements: list[dict]        # shall + AC per function
    validations: list[dict]
    fr_path: str
    persisted_node_count: int


# ─── nodes ──────────────────────────────────────────────────────────────────


def node_load_needs(state: State) -> State:
    g = _falkor()
    rows = g.query(
        "MATCH (p:Project {name:$name})-[:HAS_NEED]->(nd:Need) "
        "RETURN p.id AS pid, nd.id AS nid, nd.statement AS stmt, nd.rationale AS rat, "
        "       nd.category AS cat ORDER BY nd.id",
        {"name": state["project_name"]},
    ).result_set
    if not rows:
        raise RuntimeError(
            f"No Need nodes for project {state['project_name']!r}; "
            "run `incose draft-needs` first."
        )
    pid = rows[0][0]
    needs = [
        {"need_id": r[1], "statement": r[2], "rationale": r[3], "category": r[4]}
        for r in rows
    ]
    # Functional decomposition starts from functional needs; non-functional
    # needs are still carried for evidence selection but the FR graph focuses
    # on functional. Quality_attributes graph handles the rest.
    fneeds = [n for n in needs if (n["category"] or "").lower() == "functional"]
    if not fneeds:
        fneeds = needs  # nothing tagged functional → use all
    print(f"[fr] loaded {len(needs)} needs ({len(fneeds)} functional) "
          f"for project_id={pid}")
    return {"needs": fneeds, "project_id": pid}


def node_retrieve_evidence(state: State) -> State:
    q = (
        f"Functional decomposition and functional requirements for "
        f"{state['project_name']}: capability discovery, function contracts, "
        f"inputs outputs triggers preconditions postconditions, acceptance criteria."
    )
    ev = retrieve_evidence(q, k_final=8)
    print(f"[fr] retrieved {len(ev)} reranked passages")
    return {"evidence": ev}


def _need_lines(needs: list[dict]) -> str:
    return "\n".join(
        f"  - {n['need_id']} ({n['category']}): {n['statement']}" for n in needs
    )


def _parse_function(raw: dict, project_name: str) -> dict | None:
    name = (raw.get("name") or "").strip()
    if not name:
        return None
    fid = short_id("fn", project_name, name)
    return {
        "function_id": fid,
        "name": name,
        "purpose": (raw.get("purpose") or "").strip(),
        "inputs": [
            {
                "name": (i.get("name") or "").strip(),
                "type": (i.get("type") or "any").strip(),
                "source": (i.get("source") or "external").strip(),
            }
            for i in (raw.get("inputs") or [])
            if (i.get("name") or "").strip()
        ],
        "outputs": [
            {
                "name": (o.get("name") or "").strip(),
                "type": (o.get("type") or "any").strip(),
                "sink": (o.get("sink") or "external").strip(),
            }
            for o in (raw.get("outputs") or [])
            if (o.get("name") or "").strip()
        ],
        "trigger": {
            "kind": (raw.get("trigger", {}).get("kind") or "event").strip(),
            "description": (raw.get("trigger", {}).get("description") or "").strip(),
        },
        "precondition": (raw.get("precondition") or "").strip(),
        "postcondition": (raw.get("postcondition") or "").strip(),
        "source_need_ids": [
            s for s in (raw.get("source_need_ids") or []) if isinstance(s, str)
        ],
    }


def node_decompose_functions(state: State) -> State:
    client = qwen_client_instance()
    user = (
        f"Project: {state['project_name']}\n\n"
        f"Functional needs:\n{_need_lines(state['needs'])}\n\n"
        f"Relevant SWE-canon guidance:\n"
        f"{evidence_block(state['evidence'], limit=6, max_chars=500)}\n\n"
        "Return JSON."
    )
    obj = qwen_json(client, DECOMPOSE_SYSTEM, user, max_tokens=4000)
    functions: list[dict] = []
    for raw in obj.get("functions", []):
        f = _parse_function(raw, state["project_name"])
        if f:
            functions.append(f)
    # Dedup by name (keeps first)
    seen: set[str] = set()
    dedup: list[dict] = []
    for f in functions:
        key = f["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(f)
    print(f"[fr] decomposed → {len(dedup)} functions (qwen calls={client.calls})")
    return {"functions": dedup}


def _compute_flow_locally(functions: list[dict]) -> dict:
    """Deterministic flow analysis. Beats asking the model to do it."""
    by_input: dict[str, list[tuple[str, str]]] = {}    # data_name → [(fn, source)]
    by_output: dict[str, list[tuple[str, str]]] = {}   # data_name → [(fn, sink)]
    for f in functions:
        for i in f["inputs"]:
            by_input.setdefault(i["name"].lower(), []).append((f["name"], i["source"]))
        for o in f["outputs"]:
            by_output.setdefault(o["name"].lower(), []).append((f["name"], o["sink"]))

    orphan_inputs = []
    for f in functions:
        for i in f["inputs"]:
            src = (i.get("source") or "external").lower()
            if src in ("external", "system_state"):
                continue
            # source names another function's output OR another data item;
            # accept if any function outputs a data item by that name.
            if i["name"].lower() not in by_output and src not in by_output:
                orphan_inputs.append(
                    {"function": f["name"], "input_name": i["name"],
                     "declared_source": i["source"]}
                )

    orphan_outputs = []
    for f in functions:
        for o in f["outputs"]:
            snk = (o.get("sink") or "external").lower()
            if snk in ("external", "system_state"):
                continue
            if o["name"].lower() not in by_input and snk not in by_input:
                orphan_outputs.append(
                    {"function": f["name"], "output_name": o["name"],
                     "declared_sink": o["sink"]}
                )

    dependencies = []
    for f in functions:
        for o in f["outputs"]:
            for cons_fn, _ in by_input.get(o["name"].lower(), []):
                if cons_fn == f["name"]:
                    continue
                dependencies.append(
                    {"producer": f["name"], "consumer": cons_fn,
                     "data_item": o["name"]}
                )

    boundary = sorted({
        f["name"]
        for f in functions
        if any((i.get("source") or "").lower() == "external" for i in f["inputs"])
        or any((o.get("sink") or "").lower() == "external" for o in f["outputs"])
    })

    return {
        "orphan_inputs": orphan_inputs,
        "orphan_outputs": orphan_outputs,
        "dependencies": dependencies,
        "boundary_functions": boundary,
    }


def node_analyse_flow(state: State) -> State:
    flow = _compute_flow_locally(state["functions"])
    print(
        f"[fr] flow: {len(flow['dependencies'])} dependencies, "
        f"{len(flow['boundary_functions'])} boundary functions, "
        f"{len(flow['orphan_inputs'])} orphan inputs, "
        f"{len(flow['orphan_outputs'])} orphan outputs"
    )
    return {"flow": flow}


def node_refine_decomposition(state: State) -> State:
    flow = state["flow"]
    if not flow["orphan_inputs"] and not flow["orphan_outputs"]:
        print("[fr] no flow issues — skipping refinement")
        return {"patches": []}

    client = qwen_client_instance()
    catalog = "\n".join(
        f"  - {f['name']}: inputs={[i['name'] for i in f['inputs']]}, "
        f"outputs={[o['name'] for o in f['outputs']]}"
        for f in state["functions"]
    )
    issues = (
        f"Orphan inputs ({len(flow['orphan_inputs'])}):\n"
        + "\n".join(f"  - {o['function']}: {o['input_name']} "
                    f"(declared source: {o['declared_source']})"
                    for o in flow["orphan_inputs"][:20])
        + f"\n\nOrphan outputs ({len(flow['orphan_outputs'])}):\n"
        + "\n".join(f"  - {o['function']}: {o['output_name']} "
                    f"(declared sink: {o['declared_sink']})"
                    for o in flow["orphan_outputs"][:20])
    )
    user = (
        f"Function catalog:\n{catalog}\n\n{issues}\n\nReturn JSON."
    )
    try:
        obj = qwen_json(client, REFINE_SYSTEM, user, max_tokens=2000)
    except Exception as e:  # noqa: BLE001
        print(f"[fr] refine failed: {e}; continuing without patches")
        return {"patches": []}
    patches = obj.get("patches", []) or []

    # Apply patches conservatively.
    fn_by_name = {f["name"].lower(): f for f in state["functions"]}
    for p in patches:
        op = (p.get("op") or "").strip().lower()
        target = (p.get("function") or "").strip().lower()
        if op == "add_function" and p.get("new_function"):
            nf = _parse_function(p["new_function"], state["project_name"])
            if nf and nf["name"].lower() not in fn_by_name:
                fn_by_name[nf["name"].lower()] = nf
        elif op == "rewire_input" and target in fn_by_name and p.get("input_name"):
            for i in fn_by_name[target]["inputs"]:
                if i["name"].lower() == p["input_name"].lower():
                    i["source"] = (p.get("new_source") or i["source"]).strip()
        elif op == "rewire_output" and target in fn_by_name and p.get("output_name"):
            for o in fn_by_name[target]["outputs"]:
                if o["name"].lower() == p["output_name"].lower():
                    o["sink"] = (p.get("new_sink") or o["sink"]).strip()
        elif op == "delete_function" and target in fn_by_name:
            del fn_by_name[target]

    refined = list(fn_by_name.values())
    new_flow = _compute_flow_locally(refined)
    print(
        f"[fr] refinement applied {len(patches)} patches; "
        f"orphans: {len(flow['orphan_inputs'])}→{len(new_flow['orphan_inputs'])} in, "
        f"{len(flow['orphan_outputs'])}→{len(new_flow['orphan_outputs'])} out"
    )
    return {"functions": refined, "flow": new_flow, "patches": patches}


def _function_block(f: dict) -> str:
    ins = ", ".join(f"{i['name']}:{i['type']}" for i in f["inputs"]) or "—"
    outs = ", ".join(f"{o['name']}:{o['type']}" for o in f["outputs"]) or "—"
    return (
        f"  name: {f['name']}\n"
        f"  purpose: {f['purpose']}\n"
        f"  inputs: {ins}\n"
        f"  outputs: {outs}\n"
        f"  trigger: {f['trigger']['kind']} — {f['trigger']['description']}\n"
        f"  precondition: {f['precondition']}\n"
        f"  postcondition: {f['postcondition']}"
    )


def node_derive_shalls(state: State) -> State:
    client = qwen_client_instance()
    requirements: list[dict] = []
    for f in state["functions"]:
        user = (
            f"Function contract:\n{_function_block(f)}\n\n"
            f"Source needs: {', '.join(f['source_need_ids']) or '—'}\n\n"
            "Return JSON."
        )
        try:
            obj = qwen_json(client, SHALL_SYSTEM, user, max_tokens=1200)
        except Exception as e:  # noqa: BLE001
            print(f"[fr] shall derivation failed for {f['name']}: {e}")
            continue
        for r in obj.get("requirements", []):
            stmt = (r.get("statement") or "").strip()
            if not stmt:
                continue
            req_id = short_id("FR", f["function_id"], stmt)
            acs = []
            for k, ac in enumerate(r.get("acceptance_criteria", []) or []):
                ac_id = short_id("AC", req_id, str(k), ac.get("when", ""))
                acs.append({
                    "ac_id": ac_id,
                    "given": (ac.get("given") or "").strip(),
                    "when": (ac.get("when") or "").strip(),
                    "then": (ac.get("then") or "").strip(),
                })
            requirements.append({
                "req_id": req_id,
                "function_id": f["function_id"],
                "function_name": f["name"],
                "statement": stmt,
                "rationale": (r.get("rationale") or "").strip(),
                "verification_method": (r.get("verification_method") or "Test").strip(),
                "acceptance_criteria": acs,
                "evidence_chunk_ids": [p["chunk_id"] for p in state["evidence"][:3]],
            })
    print(f"[fr] derived {len(requirements)} functional requirements "
          f"with {sum(len(r['acceptance_criteria']) for r in requirements)} ACs "
          f"(qwen calls={client.calls})")
    return {"requirements": requirements}


def node_validate(state: State) -> State:
    client = qwen_client_instance()
    fn_by_id = {f["function_id"]: f for f in state["functions"]}
    validations: list[dict] = []
    for req in state["requirements"]:
        f = fn_by_id.get(req["function_id"], {})
        ac_lines = "\n".join(
            f"  - GIVEN {ac['given']} WHEN {ac['when']} THEN {ac['then']}"
            for ac in req["acceptance_criteria"]
        )
        user = (
            f"Requirement: {req['statement']}\n"
            f"Rationale: {req['rationale']}\n"
            f"Verification method: {req['verification_method']}\n\n"
            f"Bound to function:\n{_function_block(f) if f else '  (missing)'}\n\n"
            f"Acceptance criteria:\n{ac_lines or '  (none)'}\n\n"
            "Return JSON."
        )
        try:
            obj = qwen_json(client, VALIDATE_SYSTEM, user, max_tokens=1000)
        except Exception as e:  # noqa: BLE001
            print(f"[fr] validate failed for {req['req_id']}: {e}")
            continue
        validations.append({
            "req_id": req["req_id"],
            "scores": obj.get("scores", {}),
            "overall": float(obj.get("overall", 0.0) or 0.0),
            "pass": bool(obj.get("pass", False)),
        })
    n_pass = sum(1 for v in validations if v["pass"])
    print(f"[fr] validated {len(validations)} reqs ({n_pass} pass) "
          f"(qwen calls={client.calls})")
    return {"validations": validations}


def node_emit_fr_spec(state: State) -> State:
    val_by_req = {v["req_id"]: v for v in state["validations"]}
    reqs_by_fn: dict[str, list[dict]] = {}
    for r in state["requirements"]:
        reqs_by_fn.setdefault(r["function_id"], []).append(r)

    lines: list[str] = [
        f"# Functional Requirements — {state['project_name']}",
        "",
        f"_Generated {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z "
        "by functional_requirements workflow._",
        "",
        f"This document is **function-first**. The unit of engineering substance is "
        "the *function* (a transformation with typed inputs, typed outputs, a "
        "trigger, and pre/postconditions). Functional requirements are bound to "
        "functions; acceptance criteria are written against function contracts.",
        "",
        f"- {len(state['functions'])} functions",
        f"- {len(state['flow']['dependencies'])} producer→consumer dependencies",
        f"- {len(state['flow']['boundary_functions'])} boundary functions",
        f"- {len(state['requirements'])} functional requirements "
        f"({sum(1 for v in state['validations'] if v['pass'])} passing 29148+substance checks)",
        "",
        "## 1. Function Catalog",
        "",
        "| ID | Function | Trigger | #In | #Out | #FRs |",
        "|---|---|---|---|---|---|",
    ]
    for f in state["functions"]:
        n_reqs = len(reqs_by_fn.get(f["function_id"], []))
        lines.append(
            f"| `{f['function_id']}` | **{f['name']}** | {f['trigger']['kind']} | "
            f"{len(f['inputs'])} | {len(f['outputs'])} | {n_reqs} |"
        )

    lines += ["", "## 2. Function Dependency Graph", ""]
    if state["flow"]["dependencies"]:
        lines += ["| Producer | Data Item | Consumer |", "|---|---|---|"]
        for d in state["flow"]["dependencies"]:
            lines.append(f"| {d['producer']} | `{d['data_item']}` | {d['consumer']} |")
    else:
        lines.append("_No internal dependencies — every function is a boundary function._")

    if state["flow"]["orphan_inputs"] or state["flow"]["orphan_outputs"]:
        lines += ["", "## 2a. Residual Orphans (gaps in the decomposition)", ""]
        for o in state["flow"]["orphan_inputs"]:
            lines.append(
                f"- **input gap**: `{o['function']}` declares input `{o['input_name']}` "
                f"with source `{o['declared_source']}` — no producer found."
            )
        for o in state["flow"]["orphan_outputs"]:
            lines.append(
                f"- **output gap**: `{o['function']}` declares output `{o['output_name']}` "
                f"with sink `{o['declared_sink']}` — no consumer found."
            )

    lines += ["", "## 3. Function Specifications", ""]
    for f in state["functions"]:
        lines.append(f"### 3.{state['functions'].index(f) + 1} {f['name']}  `{f['function_id']}`")
        lines.append("")
        lines.append(f"_{f['purpose']}_")
        lines.append("")
        lines.append("**Contract**")
        lines.append("")
        lines.append(f"- **Trigger:** {f['trigger']['kind']} — {f['trigger']['description']}")
        lines.append(f"- **Precondition:** {f['precondition'] or '—'}")
        lines.append(f"- **Postcondition:** {f['postcondition'] or '—'}")
        if f["inputs"]:
            lines.append("- **Inputs:**")
            for i in f["inputs"]:
                lines.append(f"  - `{i['name']}` : {i['type']}  ← {i['source']}")
        if f["outputs"]:
            lines.append("- **Outputs:**")
            for o in f["outputs"]:
                lines.append(f"  - `{o['name']}` : {o['type']}  → {o['sink']}")
        lines.append("")
        rs = reqs_by_fn.get(f["function_id"], [])
        if rs:
            lines.append("**Functional Requirements**")
            lines.append("")
            for r in rs:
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

    lines += ["## 4. Traceability — Function ← Need", "",
              "| Function | Source Needs |", "|---|---|"]
    for f in state["functions"]:
        lines.append(f"| {f['name']} | {', '.join(f['source_need_ids']) or '—'} |")

    md = "\n".join(lines)
    out_dir = STATE_DIR / "functional_requirements"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", state["project_name"].lower()).strip("-")
    out_path = out_dir / f"{slug}-fr-{_dt.datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.md"
    out_path.write_text(md)
    print(f"[fr] wrote → {out_path}")
    return {"fr_path": str(out_path)}


def node_persist(state: State) -> State:
    g = _falkor()
    for label in ("Function", "DataItem", "Trigger", "Requirement", "AcceptanceCriterion"):
        ensure_index(g, label)

    pid = state["project_id"]
    # Functions + Triggers + DataItems
    for f in state["functions"]:
        g.query(
            "MERGE (fn:Function {id:$id}) SET fn.name=$name, fn.purpose=$purp, "
            "fn.precondition=$pre, fn.postcondition=$post, fn.project_id=$pid",
            {"id": f["function_id"], "name": f["name"], "purp": f["purpose"],
             "pre": f["precondition"], "post": f["postcondition"], "pid": pid},
        )
        g.query(
            "MATCH (p:Project {id:$pid}),(fn:Function {id:$fid}) "
            "MERGE (p)-[:HAS_FUNCTION]->(fn)",
            {"pid": pid, "fid": f["function_id"]},
        )

        trig_id = short_id("trg", f["function_id"], f["trigger"]["kind"],
                           f["trigger"]["description"])
        g.query(
            "MERGE (t:Trigger {id:$id}) SET t.kind=$kind, t.description=$desc",
            {"id": trig_id, "kind": f["trigger"]["kind"],
             "desc": f["trigger"]["description"]},
        )
        g.query(
            "MATCH (fn:Function {id:$fid}),(t:Trigger {id:$tid}) "
            "MERGE (fn)-[:TRIGGERED_BY]->(t)",
            {"fid": f["function_id"], "tid": trig_id},
        )

        for i in f["inputs"]:
            di_id = short_id("di", pid, i["name"], i["type"])
            g.query(
                "MERGE (d:DataItem {id:$id}) SET d.name=$name, d.type=$type",
                {"id": di_id, "name": i["name"], "type": i["type"]},
            )
            g.query(
                "MATCH (fn:Function {id:$fid}),(d:DataItem {id:$did}) "
                "MERGE (fn)-[r:HAS_INPUT]->(d) SET r.source=$src",
                {"fid": f["function_id"], "did": di_id, "src": i["source"]},
            )
        for o in f["outputs"]:
            di_id = short_id("di", pid, o["name"], o["type"])
            g.query(
                "MERGE (d:DataItem {id:$id}) SET d.name=$name, d.type=$type",
                {"id": di_id, "name": o["name"], "type": o["type"]},
            )
            g.query(
                "MATCH (fn:Function {id:$fid}),(d:DataItem {id:$did}) "
                "MERGE (fn)-[r:PRODUCES]->(d) SET r.sink=$snk",
                {"fid": f["function_id"], "did": di_id, "snk": o["sink"]},
            )
        # Need → Function decomposition edges
        for nid in f["source_need_ids"]:
            g.query(
                "MATCH (nd:Need {id:$nid}),(fn:Function {id:$fid}) "
                "MERGE (nd)-[:DECOMPOSES_TO]->(fn)",
                {"nid": nid, "fid": f["function_id"]},
            )

    # Producer→Consumer edges from flow analysis
    fn_by_name = {f["name"]: f["function_id"] for f in state["functions"]}
    for d in state["flow"]["dependencies"]:
        a = fn_by_name.get(d["producer"])
        b = fn_by_name.get(d["consumer"])
        if not (a and b):
            continue
        g.query(
            "MATCH (a:Function {id:$aid}),(b:Function {id:$bid}) "
            "MERGE (a)-[r:FEEDS]->(b) SET r.data_item=$di",
            {"aid": a, "bid": b, "di": d["data_item"]},
        )

    # Requirements + ACs
    val_by_req = {v["req_id"]: v for v in state["validations"]}
    for r in state["requirements"]:
        v = val_by_req.get(r["req_id"], {})
        g.query(
            "MERGE (rq:Requirement {id:$id}) SET rq.statement=$stmt, "
            "rq.rationale=$rat, rq.category='functional', "
            "rq.verification_method=$vm, rq.quality_overall=$q, "
            "rq.passes_quality=$pass, rq.project_id=$pid",
            {"id": r["req_id"], "stmt": r["statement"], "rat": r["rationale"],
             "vm": r["verification_method"],
             "q": float(v.get("overall", 0.0)),
             "pass": bool(v.get("pass", False)), "pid": pid},
        )
        g.query(
            "MATCH (fn:Function {id:$fid}),(rq:Requirement {id:$rid}) "
            "MERGE (fn)-[:SPECIFIED_BY]->(rq)",
            {"fid": r["function_id"], "rid": r["req_id"]},
        )
        g.query(
            "MATCH (p:Project {id:$pid}),(rq:Requirement {id:$rid}) "
            "MERGE (p)-[:OWNS]->(rq)",
            {"pid": pid, "rid": r["req_id"]},
        )
        for ac in r["acceptance_criteria"]:
            g.query(
                "MERGE (a:AcceptanceCriterion {id:$id}) "
                "SET a.given=$g, a.when=$w, a.then=$t",
                {"id": ac["ac_id"], "g": ac["given"],
                 "w": ac["when"], "t": ac["then"]},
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

    n = (len(state["functions"]) + len(state["requirements"])
         + sum(len(r["acceptance_criteria"]) for r in state["requirements"]))
    print(f"[fr] persisted ~{n} nodes (functions + requirements + ACs) "
          f"and their substance edges")
    return {"persisted_node_count": n}


# ─── graph ──────────────────────────────────────────────────────────────────


def build_graph():
    g = StateGraph(State)
    g.add_node("load_needs", node_load_needs)
    g.add_node("retrieve_evidence", node_retrieve_evidence)
    g.add_node("decompose_functions", node_decompose_functions)
    g.add_node("analyse_flow", node_analyse_flow)
    g.add_node("refine_decomposition", node_refine_decomposition)
    g.add_node("derive_shalls", node_derive_shalls)
    g.add_node("validate", node_validate)
    g.add_node("emit_fr_spec", node_emit_fr_spec)
    g.add_node("persist", node_persist)
    g.add_edge(START, "load_needs")
    g.add_edge("load_needs", "retrieve_evidence")
    g.add_edge("retrieve_evidence", "decompose_functions")
    g.add_edge("decompose_functions", "analyse_flow")
    g.add_edge("analyse_flow", "refine_decomposition")
    g.add_edge("refine_decomposition", "derive_shalls")
    g.add_edge("derive_shalls", "validate")
    g.add_edge("validate", "emit_fr_spec")
    g.add_edge("emit_fr_spec", "persist")
    g.add_edge("persist", END)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return g, SqliteSaver.from_conn_string(str(CHECKPOINT_DB))


def run(project_name: str) -> dict:
    g, saver_cm = build_graph()
    with saver_cm as saver:
        graph = g.compile(checkpointer=saver)
        return graph.invoke(
            {"project_name": project_name},
            config={"configurable": {"thread_id": "fr-" + uuid.uuid4().hex[:8]}},
        )
