"""Shared config: LanceDB URI, table names, embedder reuse from hivemind."""
from __future__ import annotations

import os
import sys
from pathlib import Path

LANCE_URI = os.environ.get("INCOSE_LANCE_URI", "gs://hivemind-travis-memory-eu/")
CHUNKS_TABLE = "incose_chunks"
CONCEPTS_TABLE = "incose_concepts"

# Software-engineering canon (arc42, C4, 12-Factor, ADRs, DDD, eng-practices, …).
# Single table per kind with a `corpus` column for cross-corpus filtering.
SWE_CHUNKS_TABLE = "swe_chunks"
SWE_CONCEPTS_TABLE = "swe_concepts"
SWE_FALKOR_GRAPH = os.environ.get("INCOSE_SWE_FALKOR_GRAPH", "swe")

STATE_DIR = Path.home() / ".claude" / "cache" / "incose-ontology"
CHECKPOINT_DB = STATE_DIR / "checkpoints.sqlite"
LOG_PATH = STATE_DIR / "build.log"

CHUNK_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 60

HIVEMIND_PATH = Path("/mnt/projects/dev/hivemind")
if HIVEMIND_PATH.exists() and str(HIVEMIND_PATH) not in sys.path:
    sys.path.insert(0, str(HIVEMIND_PATH))
