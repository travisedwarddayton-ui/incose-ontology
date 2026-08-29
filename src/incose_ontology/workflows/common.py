"""Shared helpers for the split engineering workflows.

The engineering pipeline is now decomposed into composable LangGraphs:

  stakeholder_needs    →  Need nodes
  functional_requirements   →  Function + DataItem + FunctionalRequirement + AC nodes
  quality_attributes        →  QualityScenario + non-functional Requirement nodes
  architecture_definition   →  Element + Interface nodes, allocates Functions

Each graph reads its predecessors' nodes from FalkorDB rather than passing
dicts in-process, so partial runs and re-runs compose cleanly.
"""
from __future__ import annotations

import hashlib
import json
import re

import qwen_client  # type: ignore[import-not-found]

from ..config import SWE_CHUNKS_TABLE


# Default retrieval corpus for the engineering pipeline. INCOSE handbook is the
# fallback when SWE corpus isn't built yet; SWE is the target.
DEFAULT_EVIDENCE_TABLE = SWE_CHUNKS_TABLE


def short_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
    return f"{prefix}_{h}"


def ensure_index(g, label: str, prop: str = "id") -> None:
    """Idempotent CREATE INDEX — FalkorDB raises if the index already exists.

    Pinned in design doc §7.1.4 / §7.2.9 — every persist node calls this
    instead of bare CREATE INDEX so re-runs work.
    """
    try:
        g.query(f"CREATE INDEX FOR (n:{label}) ON (n.{prop})")
    except Exception as e:  # noqa: BLE001
        if "already indexed" in str(e).lower():
            return
        raise


def qwen_client_instance() -> "qwen_client.QwenClient":
    return qwen_client.QwenClient()


def qwen_json(client, system: str, user: str, max_tokens: int = 1024) -> dict:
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


def evidence_block(passages: list[dict], limit: int = 6, max_chars: int = 600) -> str:
    out = []
    for p in passages[:limit]:
        body = p["text"][:max_chars].replace("\n", " ")
        out.append(f"- [{p['section_path']}] {body}")
    return "\n".join(out)


def retrieve_evidence(query: str, k_final: int = 8, table_name: str | None = None,
                      corpus: str | None = None) -> list[dict]:
    """Hybrid+rerank wrapper that returns dict-shaped passages ready for prompts.

    Falls back to incose_chunks if the requested SWE table is not yet built.
    """
    from ..hybrid import hybrid_search_chunks
    from ..store import connect

    table = table_name or DEFAULT_EVIDENCE_TABLE
    try:
        connect().open_table(table)
    except Exception:  # noqa: BLE001
        print(f"[evidence] {table} not present, falling back to incose_chunks")
        from ..config import CHUNKS_TABLE
        table = CHUNKS_TABLE
        corpus = None

    hits = hybrid_search_chunks(query, k_final=k_final, rerank=True,
                                table_name=table, corpus=corpus)
    return [
        {"chunk_id": h.chunk_id, "section_path": h.section_path, "text": h.text}
        for h in hits
    ]
