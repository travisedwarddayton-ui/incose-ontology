"""incose CLI — build the ontology and query it."""
from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(add_completion=False, help="INCOSE SE Handbook ontology over LanceDB")
console = Console()


@app.command()
def build_chunks(
    epub_path: Path = typer.Argument(..., exists=True, readable=True),
    manage_coder: bool = typer.Option(True, help="Stop vllm-coder.service before embed, restart after"),
):
    """Parse the EPUB, embed chunks, write to LanceDB.

    By default stops the local Qwen-Coder vLLM systemd unit so the 8B embedder
    can load on the GPU, then restarts it. Pass --no-manage-coder to skip.
    """
    from . import coder
    from .graph_chunks import run

    if manage_coder:
        console.print("[yellow]Stopping vllm-coder.service to free GPU…[/]")
        coder.stop()
    try:
        n = run(str(epub_path))
        console.print(f"[green]✓ wrote {n} chunks[/]")
    finally:
        if manage_coder:
            console.print("[yellow]Restarting vllm-coder.service (waiting for ready)…[/]")
            coder.start_and_wait()


@app.command()
def build_concepts(limit: int | None = typer.Option(None, help="Cap chunks processed (smoke test)")):
    """Extract concepts from chunks with local Qwen, embed, write to LanceDB."""
    from .graph_concepts import run

    n = run(limit)
    console.print(f"[green]✓ wrote {n} concepts[/]")


@app.command()
def swe_build_chunks(
    corpus: str = typer.Argument(..., help="Short corpus name, e.g. 'arc42'"),
    source: Path = typer.Argument(..., exists=True, help="File or directory of source documents"),
    manage_coder: bool = typer.Option(True, help="Stop vllm-coder before embed, restart after"),
):
    """Parse a SWE-canon corpus dir, embed, write to swe_chunks."""
    from . import coder
    from .graph_swe_chunks import run

    if manage_coder:
        console.print("[yellow]Stopping vllm-coder.service to free GPU…[/]")
        coder.stop()
    try:
        n = run(corpus, str(source))
        console.print(f"[green]✓ wrote {n} chunks for corpus {corpus!r}[/]")
    finally:
        if manage_coder:
            console.print("[yellow]Restarting vllm-coder.service (waiting for ready)…[/]")
            coder.start_and_wait()


@app.command()
def swe_build_concepts(
    corpus: str | None = typer.Option(None, help="Restrict to one corpus name; omit for all"),
    limit: int | None = typer.Option(None, help="Cap chunks processed (smoke test)"),
):
    """Extract software-canon concepts from swe_chunks via local Qwen."""
    from .graph_swe_concepts import run

    n = run(corpus_filter=corpus, chunk_limit=limit)
    console.print(f"[green]✓ wrote {n} swe concepts[/]")


@app.command()
def swe_build_falkor():
    """Push swe concepts + chunks into the swe FalkorDB graph."""
    from .graph_swe_falkor import run

    out = run()
    console.print(
        f"[green]✓ swe FalkorDB: {out['nodes']} nodes, {out['edges']} CO_OCCURS_WITH edges[/]"
    )


@app.command()
def swe_build_all(
    root: Path = typer.Option(
        Path("/mnt/projects/dev/incose-ontology/sources/swe"),
        exists=True, help="Root containing per-corpus subdirectories",
    ),
    only: list[str] | None = typer.Option(
        None, "--only", help="Restrict to listed corpus names; default = all subdirs + ddd-reference.pdf",
    ),
):
    """Convenience: chunks → concepts → falkor across all SWE corpora under `root`."""
    from . import coder
    from .graph_swe_chunks import run as run_chunks
    from .graph_swe_concepts import run as run_concepts
    from .graph_swe_falkor import run as run_falkor

    # Discover corpora: each top-level subdir + each top-level *.pdf
    items: list[tuple[str, Path]] = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            items.append((p.name, p))
        elif p.is_file() and p.suffix.lower() == ".pdf":
            items.append((p.stem, p))
    if only:
        items = [it for it in items if it[0] in set(only)]
    if not items:
        raise typer.BadParameter(f"no corpora found under {root}")

    console.print(f"[bold]swe-build-all[/] — {len(items)} corpora: {[n for n, _ in items]}")

    # Stage 1: chunks. Stop coder once for the whole sweep, restart at end.
    console.print("[yellow]Stopping vllm-coder.service for embed phase…[/]")
    coder.stop()
    try:
        for name, path in items:
            console.print(f"[bold cyan]→ chunks: {name}[/]  ({path})")
            try:
                n = run_chunks(name, str(path))
                console.print(f"  [green]✓ {n} chunks[/]")
            except Exception as e:  # noqa: BLE001
                console.print(f"  [red]✗ {name} failed: {e}[/]")
    finally:
        console.print("[yellow]Restarting vllm-coder.service (waiting for ready)…[/]")
        coder.start_and_wait()

    # Stage 2: concepts (uses Qwen — coder must be UP). The concepts graph
    # itself pauses/resumes coder for its embed step.
    console.print("[bold cyan]→ swe-build-concepts (all corpora)[/]")
    n_concepts = run_concepts()
    console.print(f"[green]✓ {n_concepts} swe concepts[/]")

    # Stage 3: FalkorDB ingest (no GPU).
    console.print("[bold cyan]→ swe-build-falkor[/]")
    out = run_falkor()
    console.print(f"[green]✓ FalkorDB: {out['nodes']} nodes, {out['edges']} edges[/]")


@app.command()
def query(
    text: str,
    k: int = 8,
    kind: str = typer.Option("chunks", help="chunks|concepts|both"),
    hybrid: bool = typer.Option(False, "--hybrid", help="Dense + BM25 fused with RRF (chunks only)"),
    rerank: bool = typer.Option(False, "--rerank", help="Apply Qwen3-Reranker over fused pool (implies --hybrid)"),
):
    """Semantic search across chunks and/or concepts."""
    from .retrieve import search_chunks, search_concepts

    if kind in ("chunks", "both"):
        if hybrid or rerank:
            from .hybrid import hybrid_search_chunks

            hits = hybrid_search_chunks(text, k_final=k, rerank=rerank)
            title = f"Chunks ({'hybrid+rerank' if rerank else 'hybrid'}) for: {text!r}"
            table = Table(title=title, show_lines=True)
            table.add_column("score", style="dim", width=8)
            table.add_column("d/s", style="dim", width=8)
            table.add_column("section", style="cyan", width=40)
            table.add_column("text")
            for h in hits:
                score = f"{h.rerank_score:.3f}" if h.rerank_score is not None else f"{h.rrf_score:.3f}"
                ranks = f"{h.dense_rank or '-'}/{h.fts_rank or '-'}"
                table.add_row(score, ranks, h.section_path[:40], h.text[:300] + ("…" if len(h.text) > 300 else ""))
            console.print(table)
        else:
            hits = search_chunks(text, k=k)
            table = Table(title=f"Chunks for: {text!r}", show_lines=True)
            table.add_column("dist", style="dim", width=6)
            table.add_column("section", style="cyan", width=40)
            table.add_column("text")
            for h in hits:
                table.add_row(f"{h.distance:.3f}", h.section_path[:40], h.text[:300] + ("…" if len(h.text) > 300 else ""))
            console.print(table)

    if kind in ("concepts", "both"):
        chits = search_concepts(text, k=k)
        if chits:
            table = Table(title=f"Concepts for: {text!r}", show_lines=True)
            table.add_column("dist", style="dim", width=6)
            table.add_column("type", style="magenta", width=10)
            table.add_column("name", style="bold", width=30)
            table.add_column("description")
            for h in chits:
                table.add_row(f"{h.distance:.3f}", h.type, h.name, h.description)
            console.print(table)
        else:
            console.print("[yellow]No concepts table yet — run `incose build-concepts` first.[/]")


@app.command()
def draft_requirements(
    project_spec: Path = typer.Argument(..., exists=True, readable=True,
                                        help="YAML file with project_name, mission, scope, stakeholders[]"),
):
    """Run the §4.3 Requirements Definition workflow on a project YAML spec.

    Pulls structural template from FalkorDB, evidence via hybrid+rerank, then
    Qwen elicits stakeholder needs, derives requirements, validates against
    ISO/IEC/IEEE 29148 criteria, emits a Markdown spec, and persists
    Project/Stakeholder/Need/Requirement nodes back into the graph.
    """
    import yaml

    from .workflows.requirements_definition import run as _run_4_3

    spec = yaml.safe_load(project_spec.read_text())
    required = {"project_name", "mission", "scope", "stakeholders"}
    missing = required - set(spec)
    if missing:
        raise typer.BadParameter(f"project spec missing keys: {missing}")

    console.print(f"[bold]§4.3 Requirements Definition[/] — {spec['project_name']}")
    out = _run_4_3(spec)

    summary = Table(title="§4.3 run summary")
    summary.add_column("metric"); summary.add_column("value", justify="right")
    summary.add_row("stakeholders", str(len(spec["stakeholders"])))
    summary.add_row("needs elicited", str(len(out.get("needs", []))))
    summary.add_row("requirements derived", str(len(out.get("requirements", []))))
    n_pass = sum(1 for v in out.get("validations", []) if v.get("pass"))
    summary.add_row("requirements pass quality", f"{n_pass}/{len(out.get('validations', []))}")
    summary.add_row("nodes persisted", str(out.get("persisted_node_count", 0)))
    summary.add_row("spec path", out.get("spec_path", "—"))
    console.print(summary)


@app.command()
def draft_architecture(
    project_name: str = typer.Argument(..., help="Project name from a prior `draft-requirements` run"),
):
    """Run the §4.4 Architecture Definition workflow on an existing project.

    Consumes Requirement nodes that the §4.3 run produced for the named project,
    proposes a logical decomposition, allocates each requirement to an element,
    derives cross-element interfaces, emits an Architecture Description Markdown,
    and persists Element / Interface nodes plus ALLOCATED and CONNECTS_VIA edges
    back into FalkorDB.
    """
    from .workflows.architecture_definition import run as _run_4_4

    console.print(f"[bold]§4.4 Architecture Definition[/] — {project_name}")
    out = _run_4_4(project_name)

    summary = Table(title="§4.4 run summary")
    summary.add_column("metric"); summary.add_column("value", justify="right")
    summary.add_row("requirements consumed", str(len(out.get("requirements", []))))
    summary.add_row("elements proposed", str(len(out.get("elements", []))))
    summary.add_row("allocations (req→elem)", str(len(out.get("allocations", []))))
    allocated = {a["req_id"] for a in out.get("allocations", [])}
    orphans = len(out.get("requirements", [])) - len(allocated)
    summary.add_row("unallocated requirements", str(orphans))
    summary.add_row("interfaces identified", str(len(out.get("interfaces", []))))
    summary.add_row("nodes persisted", str(out.get("persisted_node_count", 0)))
    summary.add_row("arch path", out.get("arch_path", "—"))
    console.print(summary)


@app.command()
def requirements_context(
    draft: str = typer.Argument(..., help="A draft requirement, a need statement, or a topic."),
    k_passages: int = typer.Option(6, help="Reranked top-k passages to surface as evidence"),
    k_concepts: int = typer.Option(8, help="Top concepts (semantic neighbors)"),
    hop_depth: int = typer.Option(1, help="Graph hops from seed concepts via CO_OCCURS_WITH"),
):
    """Full evidence pack for drafting/critiquing a requirement.

    Bundles: hybrid+reranked passages (lexical + semantic + cross-encoder),
    semantically-nearest typed concepts, and graph-expanded related Processes,
    Methods, Artifacts, Standards via FalkorDB co-occurrence.
    """
    from rich.rule import Rule

    from .hybrid import hybrid_search_chunks
    from .retrieve import search_concepts

    console.print(Rule(f"[bold]Evidence for:[/] {draft!r}"))

    passages = hybrid_search_chunks(draft, k_final=k_passages, rerank=True)
    ptbl = Table(title="Top passages (hybrid + Qwen3-Reranker)", show_lines=True)
    ptbl.add_column("rerank", width=7); ptbl.add_column("d/s", width=8)
    ptbl.add_column("section", style="cyan", width=36); ptbl.add_column("text")
    for h in passages:
        ptbl.add_row(
            f"{h.rerank_score:.3f}" if h.rerank_score else "-",
            f"{h.dense_rank or '-'}/{h.fts_rank or '-'}",
            h.section_path[:36],
            h.text[:280] + ("…" if len(h.text) > 280 else ""),
        )
    console.print(ptbl)

    concepts = search_concepts(draft, k=k_concepts)
    if not concepts:
        console.print("[yellow]No concepts yet — run `incose build-concepts`.[/]")
        return
    ctbl = Table(title="Nearest typed concepts (dense)", show_lines=True)
    ctbl.add_column("dist", width=6); ctbl.add_column("type", style="magenta", width=10)
    ctbl.add_column("name", style="bold", width=30); ctbl.add_column("description")
    for h in concepts:
        ctbl.add_row(f"{h.distance:.3f}", h.type, h.name, h.description[:160])
    console.print(ctbl)

    try:
        from .graph_falkor import _falkor

        g = _falkor()
        seed_names = [c.name for c in concepts[:5]]
        cypher = (
            "MATCH (seed:Concept)-[:CO_OCCURS_WITH*1.." + str(hop_depth) + "]-(rel:Concept) "
            "WHERE seed.name IN $names AND rel.name <> seed.name "
            "RETURN DISTINCT rel.type AS type, rel.name AS name, rel.description AS description "
            "ORDER BY type, name LIMIT 30"
        )
        rows = g.query(cypher, {"names": seed_names}).result_set
        if rows:
            gtbl = Table(title=f"Graph-expanded neighbors (depth {hop_depth}) of {seed_names}", show_lines=True)
            gtbl.add_column("type", style="magenta", width=10)
            gtbl.add_column("name", style="bold", width=30)
            gtbl.add_column("description")
            for r in rows:
                gtbl.add_row(str(r[0]), str(r[1]), str(r[2])[:160])
            console.print(gtbl)
    except Exception as e:  # noqa: BLE001
        console.print(f"[dim]FalkorDB skipped: {e}[/]")


@app.command()
def build_falkor():
    """Push concepts + chunks into FalkorDB as a property graph."""
    from .graph_falkor import run

    out = run()
    console.print(f"[green]✓ FalkorDB: {out['nodes']} nodes, {out['edges']} CO_OCCURS_WITH edges[/]")


@app.command()
def cypher(query_text: str, params_json: str = typer.Option("{}", help="JSON dict of cypher params")):
    """Run an arbitrary Cypher query against the incose FalkorDB graph."""
    import json as _json

    from .graph_falkor import _falkor

    g = _falkor()
    params = _json.loads(params_json)
    result = g.query(query_text, params)
    rows = list(result.result_set)
    if not rows:
        console.print("[yellow](no rows)[/]")
        return
    headers = result.header or [(0, f"c{i}") for i in range(len(rows[0]))]
    table = Table(title=f"Cypher → {len(rows)} rows", show_lines=True)
    for h in headers:
        table.add_column(str(h[1]))
    for row in rows[:50]:
        table.add_row(*[str(v)[:120] for v in row])
    console.print(table)
    if len(rows) > 50:
        console.print(f"[dim]…{len(rows) - 50} more[/]")


@app.command(name="draft-needs")
def draft_needs(yaml_path: Path = typer.Argument(..., exists=True, readable=True)):
    """Run the stakeholder_needs LangGraph on a project YAML."""
    import yaml as _yaml
    from .workflows import stakeholder_needs

    spec = _yaml.safe_load(yaml_path.read_text())
    out = stakeholder_needs.run(spec)
    console.print(Panel.fit(
        f"[green]✓ stakeholder_needs[/] — "
        f"{out.get('persisted_node_count', 0)} nodes persisted, "
        f"{len(out.get('needs', []))} needs elicited\n"
        f"[dim]doc:[/] {out.get('needs_path', '?')}",
        title=f"Dio needs · {spec.get('project_name')}",
    ))


@app.command(name="draft-functions")
def draft_functions(project_name: str = typer.Argument(..., help="Project.name from a prior draft-needs run")):
    """Run the functional_requirements LangGraph: function-decomposition-first."""
    from .workflows import functional_requirements

    out = functional_requirements.run(project_name)
    fns = out.get("functions", [])
    flow = out.get("flow", {}) or {}
    reqs = out.get("requirements", [])
    console.print(Panel.fit(
        f"[green]✓ functional_requirements[/]\n"
        f"  functions:    {len(fns)}\n"
        f"  FEEDS edges:  {len(flow.get('dependencies', []))}\n"
        f"  boundary fns: {len(flow.get('boundary_functions', []))}\n"
        f"  orphan in/out: {len(flow.get('orphan_inputs', []))} / {len(flow.get('orphan_outputs', []))}\n"
        f"  requirements: {len(reqs)} ({sum(1 for v in out.get('validations', []) if v['pass'])} pass)\n"
        f"[dim]spec:[/] {out.get('fr_path', '?')}",
        title=f"Dio Function DAG · {project_name}",
    ))


@app.command(name="draft-quality")
def draft_quality(project_name: str = typer.Argument(...)):
    """Run the quality_attributes LangGraph: ISO 25010 scenarios + NFRs."""
    from .workflows import quality_attributes

    out = quality_attributes.run(project_name)
    console.print(Panel.fit(
        f"[green]✓ quality_attributes[/]\n"
        f"  scenarios: {len(out.get('scenarios', []))}\n"
        f"  NFRs:      {len(out.get('requirements', []))}\n"
        f"[dim]spec:[/] {out.get('qa_path', '?')}",
        title=f"Dio NFRs · {project_name}",
    ))


@app.command()
def status():
    """Show what's in LanceDB."""
    from .config import CHUNKS_TABLE, CONCEPTS_TABLE, SWE_CHUNKS_TABLE, SWE_CONCEPTS_TABLE
    from .store import connect

    db = connect()
    names = db.table_names()
    tbl = Table(title="incose-ontology — LanceDB tables")
    tbl.add_column("table")
    tbl.add_column("rows", justify="right")
    for name in (CHUNKS_TABLE, CONCEPTS_TABLE, SWE_CHUNKS_TABLE, SWE_CONCEPTS_TABLE):
        if name in names:
            t = db.open_table(name)
            tbl.add_row(name, str(t.count_rows()))
        else:
            tbl.add_row(name, "[dim]not created[/]")
    console.print(tbl)

    # Per-corpus breakdown for swe_chunks
    if SWE_CHUNKS_TABLE in names:
        df = db.open_table(SWE_CHUNKS_TABLE).to_pandas()
        if not df.empty and "corpus" in df.columns:
            byc = df.groupby("corpus").size().sort_values(ascending=False)
            ctbl = Table(title="swe_chunks — per corpus")
            ctbl.add_column("corpus"); ctbl.add_column("rows", justify="right")
            for k, v in byc.items():
                ctbl.add_row(str(k), str(v))
            console.print(ctbl)

    try:
        from .graph_falkor import _falkor

        g = _falkor()
        nodes = g.query("MATCH (n) RETURN count(n)").result_set[0][0]
        edges = g.query("MATCH ()-[r]->() RETURN count(r)").result_set[0][0]
        concepts = g.query("MATCH (c:Concept) RETURN count(c)").result_set[0][0]
        ftbl = Table(title="incose-ontology — FalkorDB graph")
        ftbl.add_column("metric"); ftbl.add_column("value", justify="right")
        ftbl.add_row("nodes (total)", str(nodes))
        ftbl.add_row("concepts", str(concepts))
        ftbl.add_row("edges (total)", str(edges))
        console.print(ftbl)
    except Exception as e:  # noqa: BLE001
        console.print(f"[dim]FalkorDB unreachable ({e.__class__.__name__}): {e}[/]")


if __name__ == "__main__":
    app()
