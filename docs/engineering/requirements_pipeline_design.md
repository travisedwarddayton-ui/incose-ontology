# Engineering Design — Requirements & Architecture LangGraph Pipeline

**Status:** Draft 1 — pending user review.
**Scope:** The composable LangGraph pipeline that produces software-engineering requirements + architecture artefacts in FalkorDB, structured so Qwen-Coder can implement against the schemas without hallucination and Claude can verify by querying the graph.
**Replaces:** the monolithic `workflows/requirements_definition.py` + `workflows/architecture_definition.py`.

---

## 1. Goals & non-goals

### Goals
1. Produce engineering substance, not narrative markdown — see [[feedback-se-substance-not-shape]]. Functions, typed I/O, measurable thresholds, executable acceptance criteria.
2. Make the artefact graph the contract for downstream code generation: every node in FalkorDB is named with a typed property set so Qwen can query (`MATCH (f:Function {project_id:$pid}) RETURN f.name, f.precondition, f.postcondition`) and produce code without inventing structure.
3. Composability: each graph reads its predecessors' nodes from FalkorDB; no in-process passing. Partial / resumed runs work.
4. Idempotency: every persistence statement uses `MERGE` with stable, hash-derived IDs.
5. Evidence grounding: every derived artefact carries `:CITES` edges to the LanceDB chunks that supported it.

### Non-goals
- Code generation itself (Qwen-Coder graph is a separate pipeline that *consumes* this graph).
- UI / visualisation.
- Migration of existing INCOSE artefacts — left as-is.

---

## 2. Pipeline overview

```
                ┌───────────────────────────────────────────┐
                │       LanceDB (corpus evidence)            │
                │   incose_chunks  |  swe_chunks (by corpus)│
                └───────────────────────────────────────────┘
                                    │  hybrid_search_chunks
                                    ▼
  ┌────────────┐  Needs   ┌──────────────────────┐  Functions  ┌──────────────────────┐
  │ project    │ ──────►  │ stakeholder_needs    │ ──────────► │ functional_          │
  │ YAML       │          │ (4 nodes)             │             │ requirements (9)     │
  └────────────┘          └──────────────────────┘             │  ← centrepiece       │
                                    │                          └──────────────────────┘
                                    │                                     │ Functions + FRs + ACs
                                    │                                     │
                                    ▼ Needs                               ▼
                          ┌──────────────────────┐               ┌──────────────────────┐
                          │ quality_attributes   │  NFRs+QSs ──► │ architecture_        │
                          │ (7 nodes)            │               │ definition (7)       │
                          └──────────────────────┘               └──────────────────────┘
                                                                          │ Elements + Interfaces
                                                                          ▼
                                                                  FalkorDB `swe` graph
                                                                  (consumed by Qwen-coder
                                                                   graphs downstream)
```

Artefact flow is **node-by-node through FalkorDB**, not in-memory. Each graph's `load_*` node queries the predecessors' output explicitly.

---

## 3. Common module — `workflows/common.py`

### 3.1 Constants
- `DEFAULT_EVIDENCE_TABLE = SWE_CHUNKS_TABLE` — `"swe_chunks"`.
- Fallback chain: if `swe_chunks` not present in LanceDB → fall back to `incose_chunks`, drop the `corpus` filter, log a warning.

### 3.2 Helpers
- `short_id(prefix: str, *parts: str) -> str` — SHA-1 first 10 chars of `"|".join(parts)`, prefixed. Stable across runs.
- `qwen_client_instance() -> QwenClient` — wraps `qwen_client.QwenClient()`.
- `qwen_json(client, system: str, user: str, max_tokens: int = 1024) -> dict` — calls vLLM with `response_format={"type":"json_object"}`; if `JSONDecodeError`, strips ```json fences and retries once. Raises after second failure.
- `evidence_block(passages: list[dict], limit=6, max_chars=600) -> str` — bulleted `- [section_path] body…`.
- `retrieve_evidence(query: str, k_final=8, table_name=None, corpus=None) -> list[dict]` — hybrid+rerank, returns `[{chunk_id, section_path, text}, ...]`. Implements the fallback chain.

### 3.3 LLM JSON contract enforcement
Every LLM-calling node MUST:
1. Pass `response_format={"type":"json_object"}`.
2. Parse with `qwen_json`.
3. Validate the top-level key is the one named in the system prompt (e.g. `"functions"`, `"requirements"`).
4. Validate each item has the required fields and types declared in this design.
5. Drop (don't fail the node on) items that fail validation; log count dropped.
6. On total failure, log and return an empty list — the node always returns a dict and the graph carries on.

---

## 4. FalkorDB schema (`swe` graph)

This is the **single source of truth** for what nodes/edges Qwen-Coder can rely on. Any property not listed here does not exist.

### 4.1 Node labels

| Label | Properties (type) | Notes |
|---|---|---|
| `Project` | `id` (str, PK), `name` (str), `mission` (str), `scope` (str), `created_at` (ISO str) | one per project_name |
| `Stakeholder` | `id` (str, PK), `name` (str), `role` (str), `concerns` (str) | scoped per project |
| `Need` | `id` (str, PK), `statement` (str), `rationale` (str), `category` (str), `project_id` (str) | `category` ∈ `{functional, performance, interface, environmental, safety, security, usability, reliability, regulatory, operational}` |
| `Function` | `id` (str, PK), `name` (str), `purpose` (str), `precondition` (str), `postcondition` (str), `project_id` (str) | NEW |
| `Trigger` | `id` (str, PK), `kind` (str), `description` (str) | `kind` ∈ `{event, schedule, command, state-change}` |
| `DataItem` | `id` (str, PK), `name` (str), `type` (str) | typed I/O |
| `Requirement` | `id` (str, PK), `statement` (str), `rationale` (str), `category` (str), `verification_method` (str), `quality_overall` (float), `passes_quality` (bool), `is_nfr` (bool, default false), `project_id` (str) | both FR and NFR live here, distinguished by `category`+`is_nfr` |
| `AcceptanceCriterion` | `id` (str, PK), `given` (str), `when` (str), `then` (str) | bound to a Requirement |
| `QualityScenario` | `id` (str, PK), `attribute` (str), `source` (str), `stimulus` (str), `environment` (str), `artifact` (str), `response` (str), `response_measure` (str), `project_id` (str) | ISO 25010 6-part scenario; `response_measure` MUST contain a numeric threshold + unit |
| `Element` | `id` (str, PK), `name` (str), `responsibility` (str), `rationale` (str), `project_id` (str) | architecture |
| `Interface` | `id` (str, PK), `name` (str), `direction` (str), `kind` (str), `description` (str), `project_id` (str) | `kind` ∈ `{sync_call, async_event, batch, stream, file, db_shared, ui}` |
| `Chunk` | `id` (str, PK), … | already exists; populated by ingest pipeline; queried via `:CITES` |

### 4.2 Edge types

| Edge | From → To | Properties | Cardinality |
|---|---|---|---|
| `HAS_STAKEHOLDER` | Project → Stakeholder | — | 1:N |
| `HAS_NEED` | Stakeholder → Need, Project → Need | — | 1:N |
| `DECOMPOSES_TO` | Need → Function | — | N:N |
| `HAS_FUNCTION` | Project → Function | — | 1:N |
| `TRIGGERED_BY` | Function → Trigger | — | 1:1 (one trigger per function) |
| `HAS_INPUT` | Function → DataItem | `source` (str: "external" \| "system_state" \| `<function_name>` \| `<output_name>`) | N:N |
| `PRODUCES` | Function → DataItem | `sink` (str: "external" \| "system_state" \| `<function_name>` \| `<input_name>`) | N:N |
| `FEEDS` | Function → Function | `data_item` (str) | N:N, computed by flow analysis |
| `SPECIFIED_BY` | Function → Requirement, QualityScenario → Requirement | — | 1:N |
| `VERIFIED_BY` | Requirement → AcceptanceCriterion | — | 1:N |
| `OWNS` | Project → Requirement | — | 1:N |
| `CITES` | Requirement → Chunk | — | N:N |
| `HAS_QUALITY_SCENARIO` | Project → QualityScenario | — | 1:N |
| `DRIVES` | Need → QualityScenario | — | N:N |
| `HAS_ELEMENT` | Project → Element | — | 1:N |
| `ALLOCATED_TO` | Function → Element | `rationale` (str) | N:N (most often 1:1) |
| `CONNECTS_VIA` | Element → Interface | `role` (str: "producer" \| "consumer") | 2:1 per interface |

### 4.3 Indexes
Create at first persistence of each label:
```cypher
CREATE INDEX FOR (n:Project) ON (n.id)
CREATE INDEX FOR (n:Stakeholder) ON (n.id)
CREATE INDEX FOR (n:Need) ON (n.id)
CREATE INDEX FOR (n:Function) ON (n.id)
CREATE INDEX FOR (n:DataItem) ON (n.id)
CREATE INDEX FOR (n:Trigger) ON (n.id)
CREATE INDEX FOR (n:Requirement) ON (n.id)
CREATE INDEX FOR (n:AcceptanceCriterion) ON (n.id)
CREATE INDEX FOR (n:QualityScenario) ON (n.id)
CREATE INDEX FOR (n:Element) ON (n.id)
CREATE INDEX FOR (n:Interface) ON (n.id)
```
Index creation is idempotent in FalkorDB (errors silently swallowed in helper).

### 4.4 Invariants
The pipeline must preserve, and the test suite must check:
- I1: every `Function` has exactly one `:TRIGGERED_BY` edge.
- I2: every `Function` has ≥1 `:HAS_INPUT` OR ≥1 `:PRODUCES` (a function with no I/O is degenerate).
- I3: every `Function` has ≥1 `:SPECIFIED_BY` edge after `derive_shalls` runs (else: orphan function).
- I4: every `Requirement` with `category='functional'` has exactly one `:SPECIFIED_BY` incoming from a `Function`. Every `Requirement` with `is_nfr=true` has exactly one `:SPECIFIED_BY` incoming from a `QualityScenario`.
- I5: `Function.id` IDs are stable for `(project_name, function_name)` — re-running the graph on the same input updates properties, not creates duplicates.
- I6: `QualityScenario.response_measure` MUST contain at least one digit (`re.search(r"\d", rm)`) — validated in `derive_scenarios` node.

---

## 5. LanceDB dependencies

| Table | Used by | Required columns |
|---|---|---|
| `swe_chunks` (preferred) | All `retrieve_evidence` calls | `chunk_id`, `section_path`, `text`, `vector`, `corpus` |
| `incose_chunks` (fallback) | Same | `chunk_id`, `section_path`, `text`, `vector` (no `corpus`) |

FTS index on `text` is created lazily by `hybrid._ensure_fts_index(table_name)` — already wired.

---

## 6. State schemas (per-graph TypedDicts)

### 6.1 `stakeholder_needs.State`
```python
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
    # derived
    evidence: list[dict]      # [{chunk_id, section_path, text}]
    needs: list[dict]         # [{need_id, stakeholder, stakeholder_role, statement, rationale, category}]
    needs_path: str           # output md file
    persisted_node_count: int
```

### 6.2 `functional_requirements.State`
```python
class State(TypedDict, total=False):
    # input
    project_name: str
    # loaded
    project_id: str
    needs: list[dict]         # [{need_id, statement, rationale, category}]
    evidence: list[dict]
    # derived
    functions: list[dict]     # see Function dict shape below
    flow: dict                # {orphan_inputs:[], orphan_outputs:[], dependencies:[], boundary_functions:[]}
    patches: list[dict]       # refinement op log
    requirements: list[dict]  # [{req_id, function_id, function_name, statement, rationale, verification_method, acceptance_criteria:[{ac_id,given,when,then}], evidence_chunk_ids:[]}]
    validations: list[dict]   # [{req_id, scores:{...}, overall, pass}]
    fr_path: str
    persisted_node_count: int
```

Function dict shape (produced by `decompose_functions`, refined by `refine_decomposition`):
```python
{
    "function_id": str,              # short_id("fn", project_name, name)
    "name": str,                     # imperative verb phrase, Title Case
    "purpose": str,                  # one sentence
    "inputs": list[{"name": str, "type": str, "source": str}],   # source ∈ {"external","system_state",<fn_name>,<data_name>}
    "outputs": list[{"name": str, "type": str, "sink": str}],    # sink ∈ {"external","system_state",<fn_name>,<data_name>}
    "trigger": {"kind": str, "description": str},                # kind ∈ {event,schedule,command,state-change}
    "precondition": str,
    "postcondition": str,
    "source_need_ids": list[str],
}
```

### 6.3 `quality_attributes.State`
```python
class State(TypedDict, total=False):
    project_name: str
    project_id: str
    needs: list[dict]              # NF-tagged needs
    evidence: list[dict]
    scenarios: list[dict]          # see QualityScenario shape
    requirements: list[dict]
    validations: list[dict]
    qa_path: str
    persisted_node_count: int
```

QualityScenario shape:
```python
{
    "scenario_id": str,
    "attribute": str,              # ISO 25010 attribute
    "source": str, "stimulus": str, "environment": str, "artifact": str,
    "response": str, "response_measure": str,    # MUST contain a digit
    "source_need_ids": list[str],
}
```

### 6.4 `architecture_definition.State`
```python
class State(TypedDict, total=False):
    project_name: str
    project_id: str
    functions: list[dict]          # loaded from FalkorDB
    feeds_edges: list[dict]        # [{producer_id, consumer_id, data_item}]
    requirements: list[dict]       # loaded from FalkorDB (functional + NFR)
    evidence: list[dict]
    elements: list[dict]           # [{element_id, name, responsibility, rationale, function_ids:[]}]
    allocations: list[dict]        # [{function_id, element_id, rationale}]
    interfaces: list[dict]         # [{interface_id, name, from_id, to_id, data_items:[], direction, kind, description}]
    arch_path: str
    persisted_node_count: int
```

---

## 7. Per-node specs

For each node: **Reads**, **Writes**, **Algorithm**, **Prompt** (if LLM), **Output validation**, **Failure modes**, **Tests**.

### 7.1 `stakeholder_needs` (4 nodes)

#### 7.1.1 `node_retrieve_evidence`
- **Reads:** `project_name`, `mission`, `scope`.
- **Writes:** `evidence`.
- **Algorithm:** `retrieve_evidence(f"Stakeholder needs elicitation for {project_name}: {mission}. Scope: {scope}", k_final=6)`.
- **Failure modes:** corpus missing → fallback chain. Empty result → `evidence=[]`; downstream prompts still work, just less grounded.
- **Tests:** unit test with mocked `hybrid_search_chunks` returning 6 hits — assert state shape.

#### 7.1.2 `node_elicit_needs`
- **Reads:** `project_name`, `mission`, `scope`, `stakeholders`, `evidence`.
- **Writes:** `needs`.
- **Algorithm:** for each stakeholder, one Qwen call with `ELICIT_SYSTEM` prompt. Parse JSON. For each `n` in `obj["needs"]`, build need dict with `need_id = short_id("nd", stakeholder_name, statement)`.
- **Prompt:** ELICIT_SYSTEM (pinned in code, do not paraphrase) — requires JSON `{"needs": [{statement, rationale, category}]}`. Category enum: functional/performance/interface/environmental/safety/security/usability/reliability/regulatory/operational.
- **Output validation:** drop items missing `statement`. Lowercase + strip `category`; if not in enum, set to `"functional"` (default) and log.
- **Failure modes:** Qwen raises → log and continue with next stakeholder (don't fail the run). Empty stakeholders → `needs=[]` and warning.
- **Tests:** acceptance test on a small project YAML — assert ≥1 need per stakeholder, all needs have an in-enum category.

#### 7.1.3 `node_emit_needs_doc`
- **Reads:** `project_name`, `mission`, `scope`, `needs`.
- **Writes:** `needs_path`.
- **Algorithm:** template markdown → write to `STATE_DIR/needs/<slug>-<ts>.md`. Pure function.
- **Failure modes:** filesystem error → propagate (this is local cache dir, should not fail).
- **Tests:** snapshot test against a fixture.

#### 7.1.4 `node_persist`
- **Reads:** all of state.
- **Writes:** `persisted_node_count`.
- **Algorithm:** in this order, all MERGE:
  1. Indexes (idempotent).
  2. `MERGE (p:Project {id:$id}) SET p.name=..., p.mission=..., p.scope=..., p.created_at=$ts`.
  3. Per stakeholder: MERGE Stakeholder + MERGE (Project)-[:HAS_STAKEHOLDER]->(Stakeholder).
  4. Per need: MERGE Need; MERGE (Stakeholder)-[:HAS_NEED]->(Need); MERGE (Project)-[:HAS_NEED]->(Need).
- **Failure modes:** any query failing raises — persistence should be all-or-nothing per node. (Future: wrap in FalkorDB transaction if available.)
- **Tests:** post-run query `MATCH (p:Project {name:$n})-[:HAS_NEED]->(nd) RETURN count(nd)` ≥ #needs.

### 7.2 `functional_requirements` (9 nodes) — centrepiece, full detail

#### 7.2.1 `node_load_needs`
- **Reads:** `project_name`.
- **Writes:** `project_id`, `needs`.
- **Cypher:**
  ```cypher
  MATCH (p:Project {name:$name})-[:HAS_NEED]->(nd:Need)
  RETURN p.id AS pid, nd.id AS nid, nd.statement AS stmt,
         nd.rationale AS rat, nd.category AS cat
  ORDER BY nd.id
  ```
- **Algorithm:** filter to `category == "functional"`; if filter empty, fall back to all needs.
- **Failure modes:** zero rows → raise `RuntimeError("No Need nodes — run draft-needs first")`. This is correct because the FR graph is meaningless without needs.
- **Tests:** integration test with seeded Project/Need nodes.

#### 7.2.2 `node_retrieve_evidence`
- **Reads:** `project_name`.
- **Writes:** `evidence`.
- **Query string (pinned):** `"Functional decomposition and functional requirements for {project_name}: capability discovery, function contracts, inputs outputs triggers preconditions postconditions, acceptance criteria."`
- **Algorithm:** `retrieve_evidence(query, k_final=8)`.
- **Failure modes:** empty result → `evidence=[]`, downstream prompts still work without citations.

#### 7.2.3 `node_decompose_functions` — **the critical node**
- **Reads:** `project_name`, `needs`, `evidence`.
- **Writes:** `functions`.
- **Algorithm:**
  1. Build need_lines = newline-joined `"- {need_id} ({category}): {statement}"`.
  2. Build evidence_block (limit=6, max_chars=500).
  3. One Qwen call with `DECOMPOSE_SYSTEM` prompt, `max_tokens=4000`, `temperature=0.2`.
  4. Parse `obj["functions"]`. For each raw item, call `_parse_function(raw, project_name)` which:
     - strips/normalises fields,
     - assigns `function_id = short_id("fn", project_name, name)`,
     - defaults missing fields per the Function dict shape in §6.2.
  5. Dedupe by `name.lower()`, keep first occurrence.
- **Prompt:** DECOMPOSE_SYSTEM (pinned; verbatim in code). Requires JSON `{"functions":[{name, purpose, inputs:[{name,type,source}], outputs:[{name,type,sink}], trigger:{kind,description}, precondition, postcondition, source_need_ids:[]}]}`. Constraint: 6–14 functions, each technology-neutral, source_need_ids must reference IDs from the provided need list.
- **Output validation:**
  - drop items with empty `name`,
  - drop items where `trigger.kind` not in enum → set to `"event"` and log,
  - drop input/output entries with empty `name`,
  - if zero valid functions → raise `RuntimeError` (the run is dead).
- **Failure modes:** JSON malformed twice → `qwen_json` raises → log and re-raise; this is a hard failure (no functions means no FRs).
- **Tests:** golden test on a fixture project — assert 6 ≤ len(functions) ≤ 14, every function has ≥1 input or ≥1 output, every `source_need_id` exists in the needs list (else drop).

#### 7.2.4 `node_analyse_flow`
- **Reads:** `functions`.
- **Writes:** `flow` (dict).
- **Algorithm:** PURELY DETERMINISTIC (no LLM). See `_compute_flow_locally` pseudocode:
  ```
  by_input[name.lower()]  = [(fn_name, source) for each function input]
  by_output[name.lower()] = [(fn_name, sink)   for each function output]

  orphan_inputs  = each input where source ∉ {"external","system_state"}
                   AND input_name not in by_output
                   AND source         not in by_output
  orphan_outputs = symmetric
  dependencies   = for each output, for each function whose input shares the
                   output's lowercased name → (producer, consumer, data_item)
                   excluding self-loops
  boundary_functions = functions with any external input or any external output
  ```
- **Why deterministic:** flow integrity is structural; asking an LLM to do it (as the original `INTERFACES_SYSTEM` prompt did) is the hallucination surface. This is the kind of substance check Qwen should not be asked to do.
- **Failure modes:** none — deterministic on validated input.
- **Tests:** unit tests with hand-built function lists:
  - one with no orphans, expect `orphan_inputs == []`.
  - one with `f1 produces A`, `f2 consumes A` → expect a dependency edge.
  - one with `f1 consumes B` where source=internal but no producer → expect orphan.

#### 7.2.5 `node_refine_decomposition`
- **Reads:** `functions`, `flow`.
- **Writes:** `functions` (replaced), `flow` (recomputed), `patches`.
- **Algorithm:**
  1. If `flow.orphan_inputs == [] and flow.orphan_outputs == []` → return `{"patches": []}` (no LLM call).
  2. Else: one Qwen call with `REFINE_SYSTEM` prompt giving the catalog (name + input names + output names) and the orphan list (truncated to 20 each).
  3. Parse patches. Apply conservatively:
     - `add_function`: parse via `_parse_function`, add iff `name.lower()` not already present.
     - `rewire_input`: find function + input by name (case-insensitive), set `source`.
     - `rewire_output`: symmetric.
     - `delete_function`: remove iff present.
  4. Recompute `flow` via `_compute_flow_locally`.
- **Prompt:** REFINE_SYSTEM (pinned). Requires JSON `{"patches":[{op, function, reason, ...op-specific fields...}]}`.
- **Output validation:** unknown `op` → drop+log. Missing target function for rewire → drop+log.
- **Failure modes:** Qwen failure → log and proceed with `patches=[]` (graph still progresses; residual orphans surface in the spec).
- **Tests:** integration test with a synthetic orphan — assert at least one patch applied, orphan count decreases or stays equal.

#### 7.2.6 `node_derive_shalls`
- **Reads:** `functions`, `evidence`.
- **Writes:** `requirements`.
- **Algorithm:** ONE Qwen call PER function. For each function, build `_function_block(f)` containing name/purpose/inputs/outputs/trigger/precondition/postcondition. Call SHALL_SYSTEM prompt with `max_tokens=1200`. Parse `obj["requirements"]`. Each requirement gets `req_id = short_id("FR", function_id, statement)`. Each AC gets `ac_id = short_id("AC", req_id, str(index), when)`.
- **Prompt:** SHALL_SYSTEM (pinned). Requires JSON `{"requirements":[{statement, rationale, verification_method, acceptance_criteria:[{given,when,then}]}]}`. Constraint: 1–3 reqs per function; statement uses "shall"; each AC must reference only inputs/outputs in the function contract.
- **Output validation:**
  - drop reqs with empty statement,
  - drop reqs whose statement doesn't contain "shall" (case-insensitive) → log,
  - default `verification_method` to `"Test"` if not in enum {Inspection, Analysis, Demonstration, Test}.
- **Failure modes:** per-function failure logged, run continues (function will appear in spec with 0 FRs and surface as a quality issue).
- **Tests:** for a fixture function, assert ≥1 FR generated, AC count ≥1, all FRs contain "shall".

#### 7.2.7 `node_validate`
- **Reads:** `functions`, `requirements`.
- **Writes:** `validations`.
- **Algorithm:** one Qwen call per requirement with VALIDATE_SYSTEM prompt, scoring on the 9 IEEE 29148 criteria + 2 substance checks (`traceable_to_function`, `acceptance_executable`).
- **Prompt:** VALIDATE_SYSTEM (pinned). Returns `{"scores":{criterion:{score,feedback}}, "overall":float, "pass":bool}`. `pass` semantics: true iff every criterion ≥ 0.7 (the LLM computes this; we also verify on parse).
- **Output validation:** if `pass` is true but any criterion < 0.7, recompute `pass=False` and log discrepancy.
- **Failure modes:** per-requirement failure → omit from validations; requirement still persists with `quality_overall=0`, `passes_quality=False`.
- **Tests:** ensure `validations` has same length as `requirements` (allowing for failures) and `pass` is correct vs scores.

#### 7.2.8 `node_emit_fr_spec`
- **Reads:** all state.
- **Writes:** `fr_path`.
- **Algorithm:** template markdown with 4 sections (catalog, dependency graph, function specs, traceability). Write to `STATE_DIR/functional_requirements/<slug>-fr-<ts>.md`.
- **Failure modes:** filesystem.
- **Tests:** snapshot.

#### 7.2.9 `node_persist`
- **Reads:** all state.
- **Writes:** `persisted_node_count`.
- **Cypher (all MERGE, ordered):**
  1. Indexes for Function, DataItem, Trigger, Requirement, AcceptanceCriterion (idempotent).
  2. Per function:
     ```cypher
     MERGE (fn:Function {id:$id}) SET fn.name=$name, fn.purpose=$purp,
       fn.precondition=$pre, fn.postcondition=$post, fn.project_id=$pid
     MATCH (p:Project {id:$pid}),(fn:Function {id:$fid})
       MERGE (p)-[:HAS_FUNCTION]->(fn)
     MERGE (t:Trigger {id:$tid}) SET t.kind=$kind, t.description=$desc
     MATCH (fn),(t) MERGE (fn)-[:TRIGGERED_BY]->(t)
     -- per input:
     MERGE (d:DataItem {id:$did}) SET d.name=$name, d.type=$type
     MATCH (fn),(d) MERGE (fn)-[r:HAS_INPUT]->(d) SET r.source=$src
     -- per output: symmetric with PRODUCES + sink
     -- per source_need_id:
     MATCH (nd:Need {id:$nid}),(fn:Function {id:$fid})
       MERGE (nd)-[:DECOMPOSES_TO]->(fn)
     ```
  3. Per dependency in `flow.dependencies`:
     ```cypher
     MATCH (a:Function {id:$aid}),(b:Function {id:$bid})
       MERGE (a)-[r:FEEDS]->(b) SET r.data_item=$di
     ```
  4. Per requirement: MERGE Requirement (`category='functional'`, `is_nfr=false`), MERGE (Function)-[:SPECIFIED_BY]->(Requirement), MERGE (Project)-[:OWNS]->(Requirement); per AC: MERGE AcceptanceCriterion + (Requirement)-[:VERIFIED_BY]->(AC); per evidence chunk: MERGE (Requirement)-[:CITES]->(Chunk).
- **ID stability rule:** `Trigger.id = short_id("trg", function_id, kind, description)`, `DataItem.id = short_id("di", project_id, data_name, data_type)`. The DataItem ID being scoped to project+name+type means a single DataItem can be shared across functions, which is how `FEEDS` materialises naturally.
- **Failure modes:** propagate.
- **Tests:** post-run invariants I1–I6 check via Cypher.

### 7.3 `quality_attributes` (7 nodes)

Same skeleton as 7.2; differences:
- `node_load_needs` filters to `category ∈ {performance, reliability, security, usability, interface, environmental, safety, regulatory, operational}` (non-functional set).
- `node_derive_scenarios` (SCENARIO_SYSTEM prompt) — produces 5–10 quality scenarios. **Validation rule:** `re.search(r"\d", response_measure)` must match — drop scenarios with no numeric threshold. This is invariant I6 enforced at the produce site.
- `node_derive_nfr_shalls` (NFR_SHALL_SYSTEM prompt) — exactly one shall per scenario, with Given/When/Then mapping to environment/stimulus/response_measure.
- `node_validate` includes a 10th criterion `measurable_threshold` — must contain a digit+unit.
- `node_persist` writes Requirement with `is_nfr=true`, `category=<attribute>`.

(Full per-node detail mirrors 7.2 — written if reviewer wants; otherwise mechanical from 7.2 template.)

### 7.4 `architecture_definition` (7 nodes, refactored)

#### 7.4.1 `node_load_functions_and_reqs`
- **Cypher:**
  ```cypher
  MATCH (p:Project {name:$name})-[:HAS_FUNCTION]->(fn:Function)
  OPTIONAL MATCH (fn)-[:TRIGGERED_BY]->(t:Trigger)
  OPTIONAL MATCH (fn)-[hi:HAS_INPUT]->(di:DataItem)
  OPTIONAL MATCH (fn)-[pr:PRODUCES]->(do:DataItem)
  RETURN p.id, fn.id, fn.name, fn.purpose, fn.precondition, fn.postcondition,
         collect(DISTINCT {kind:t.kind, description:t.description})[0],
         collect(DISTINCT {name:di.name, type:di.type, source:hi.source}),
         collect(DISTINCT {name:do.name, type:do.type, sink:pr.sink})
  ```
  Plus:
  ```cypher
  MATCH (p:Project {name:$name}) -- already have pid
  MATCH (a:Function {project_id:$pid})-[r:FEEDS]->(b:Function {project_id:$pid})
  RETURN a.id, b.id, r.data_item
  ```
  Plus loaded `Requirement` rows (both functional and NFR).
- **Failure modes:** no functions → raise `RuntimeError("Run draft-functions first")`.

#### 7.4.2 `node_retrieve_evidence`
- Query: `"Logical decomposition by C4 model and arc42 building-block view, cohesion by data sharing, coupling minimisation across services."`

#### 7.4.3 `node_propose_elements`
- **Prompt:** PROPOSE_SYSTEM (rewritten to take function catalog, not shall-statements; require `function_names` array per element).
- **Output validation:** every `function_name` must be in the catalog; drop unknowns. Compute `coverage = (allocated_functions / total_functions)`; if < 0.9, log warning.

#### 7.4.4 `node_allocate_functions` (was `allocate_requirements`)
- Functions are allocated to elements — Requirements travel along automatically (via Function→Requirement SPECIFIED_BY).
- If `propose_elements` returned function_names per element, this node materialises them as `allocations` list. No extra Qwen call needed unless coverage < 0.9 (then ask Qwen to allocate residuals).

#### 7.4.5 `node_derive_interfaces`
- DETERMINISTIC FIRST: for every `FEEDS(a→b, data_item=X)` where `element(a) != element(b)`, emit an `Interface` candidate.
- Then ONE Qwen call (INTERFACES_SYSTEM rewritten) to NAME each crossing and assign a `kind` from `{sync_call, async_event, batch, stream, file, db_shared, ui}`. The candidates are the data; Qwen labels them.
- Output validation: every interface must reference a known (from_element, to_element) pair.

#### 7.4.6 `node_emit_arch_doc`
- Template markdown: catalog, allocation matrix (function → element), interface table, residual concerns.

#### 7.4.7 `node_persist`
- MERGE Element, (Project)-[:HAS_ELEMENT]->(Element), (Function)-[:ALLOCATED_TO]->(Element), MERGE Interface, (Element)-[:CONNECTS_VIA {role:'producer'|'consumer'}]->(Interface).

---

## 8. Cross-graph artefact handoff

Documented exact queries each graph's `load_*` node uses to read predecessors. **Do not free-style Cypher elsewhere.**

| Consumer graph | Reads | Cypher (canonical) |
|---|---|---|
| functional_requirements | Project + Needs | `MATCH (p:Project {name:$name})-[:HAS_NEED]->(nd:Need) RETURN p.id, nd.*` |
| quality_attributes | Project + Needs | same as above |
| architecture_definition | Project + Functions + DataItems + FEEDS + Requirements | see §7.4.1 |

Any change to predecessor schema MUST update these queries and the consumer's test fixtures.

---

## 9. CLI surface (`cli.py`)

New / renamed Click commands (replacing `draft-requirements` and `draft-architecture`):

| Command | Action | Inputs |
|---|---|---|
| `incose draft-needs <project_yaml>` | Run stakeholder_needs graph | YAML with `{project_name, mission, scope, stakeholders:[{name,role,concerns}]}` |
| `incose draft-functions <project_name>` | Run functional_requirements graph | reads needs from FalkorDB |
| `incose draft-quality <project_name>` | Run quality_attributes graph | reads needs from FalkorDB |
| `incose draft-arch <project_name>` | Run architecture_definition graph | reads functions + reqs from FalkorDB |
| `incose draft-all <project_yaml>` | Sequentially: needs → (functions ‖ quality) → arch | composite |

`draft-all` runs `functions` and `quality` in parallel (separate Python threads or asyncio; both are I/O-bound by Qwen latency). They both depend only on Needs and do not read each other.

Legacy `draft-requirements` / `draft-architecture` should be kept temporarily as aliases that print a deprecation warning and call the new commands.

---

## 10. Acceptance tests

The pipeline is accepted when, on `examples/example_swe_project.yaml` (to be authored from Dio's actual platform) end-to-end:

1. **A1 — completeness:** every functional need has ≥1 `:DECOMPOSES_TO` edge to some Function.
2. **A2 — function integrity:** every Function has exactly 1 Trigger, ≥1 input or ≥1 output, ≥1 functional Requirement.
3. **A3 — AC executability:** every Requirement has ≥1 AC; every AC's `when` references a trigger or input declared on the bound Function. (Implementable as a Cypher + string-match audit.)
4. **A4 — flow integrity:** post-refinement, `flow.orphan_inputs == []` AND `flow.orphan_outputs == []` for the example project. (If not, the spec MUST surface them in §2a so they're not hidden.)
5. **A5 — NFR measurability:** every QualityScenario.response_measure contains a digit; every NFR statement contains the same digit string.
6. **A6 — coverage:** every Function is allocated to exactly one Element; `coverage ≥ 0.95`.
7. **A7 — interface derivation:** every cross-element FEEDS edge corresponds to exactly one Interface; no Interface has an empty `kind`.
8. **A8 — idempotency:** running each graph twice on the same input yields identical FalkorDB node counts (MERGE working as advertised).
9. **A9 — qwen-coder consumability:** a hand-written Cypher (`MATCH (fn:Function {project_id:$pid}) OPTIONAL MATCH (fn)-[:HAS_INPUT]->(di) OPTIONAL MATCH (fn)-[:PRODUCES]->(do) RETURN fn, collect(di), collect(do)`) returns sufficient data to write a function stub — i.e. every function has typed inputs and typed outputs, no nulls in the schema.

---

## 11. Open questions for user review

1. **Pinning Qwen JSON output:** Qwen3-Coder-30B-AWQ on vLLM supports `response_format={"type":"json_object"}` — confirmed? If not, switch to fenced-block parsing as primary, JSON-mode as fallback.
2. **`response_format` enforcement strength:** is the current vLLM build using guided-decoding? If yes, JSON-mode is hard-enforced. If no, we need a `pydantic` validator pass per node (already partly designed; should we add `pydantic` as a dep and use models throughout?).
3. **Function dedup heuristic:** dedupe by lowercased name is crude. Should we use embedding similarity (cosine ≥ 0.92 → dedupe) and let Qwen3-Embedding-8B handle it? That adds a GPU round-trip per decompose call.
4. **Refinement loop bound:** `refine_decomposition` runs once. Should it loop until `orphan_inputs == [] AND orphan_outputs == []` OR max 3 iterations? (Adds latency.)
5. **NFR ↔ Function binding:** currently NFRs bind to QualityScenarios, not Functions. Should we add a `:CONSTRAINS` edge from `QualityScenario` to `Function` when the artifact field names a function? Useful for Qwen-coder later when deciding which functions need performance hardening.
6. **Architecture allocation parallelism:** when coverage < 0.9, we Qwen-allocate residuals. Should that be one call (all residuals at once) or one-per-residual?
7. **Existing draft code:** I have written drafts of `stakeholder_needs.py`, `functional_requirements.py`, `quality_attributes.py` and partly refactored `architecture_definition.py`. Options:
   - (a) Treat as drafts; review against this design, fix gaps, keep what aligns.
   - (b) Discard; hand this design to Qwen and have it implement node-by-node, Claude verifying each.
   - (c) Use the drafts as scaffolding for Qwen — Qwen rewrites each node body against the spec, keeps the file shape.

---

## 12. Glossary (for prompt grounding)

- **Function** — single-purpose transformation: typed inputs, typed outputs, one trigger, pre/postcondition. Verb phrase. Technology-neutral.
- **DataItem** — named, typed value flowing between functions or across the system boundary.
- **Requirement (functional)** — "shall" statement bound to one Function, with Given/When/Then ACs over that Function's contract.
- **Requirement (non-functional)** — "shall" statement bound to one QualityScenario; its threshold mirrors the scenario's response_measure.
- **QualityScenario** — Bass/Clements/Kazman 6-part NFR specification with measurable response_measure.
- **Element** — implementation-shape grouping of Functions (module/service/component). Owns a single responsibility.
- **Interface** — typed, named flow across element boundaries, derived from cross-element FEEDS edges.
