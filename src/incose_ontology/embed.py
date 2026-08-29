"""Local GPU embedder using Qwen3-Embedding-8B (4096-dim).

Requires the GPU to be free — caller must pause the coder vLLM service before
invoking the document-embed path. Query embeds at runtime go through the same
model; for normal RAG queries we load lazily and accept whatever GPU state
is available (falls back to CPU if no VRAM).
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Sequence

import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
EMBED_DIM = 4096
QUERY_INSTRUCTION = (
    "Instruct: Given a systems engineering question, retrieve relevant passages "
    "from the INCOSE Systems Engineering Handbook that answer the query.\nQuery: "
)


def _pick_device() -> str:
    if os.environ.get("INCOSE_FORCE_CPU") == "1":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    free, _total = torch.cuda.mem_get_info()
    # Need ~16GB headroom for fp16 8B model + activations.
    if free < 18 * 1024 * 1024 * 1024:
        print(f"[embed] only {free / 1e9:.1f} GB free on GPU — falling back to CPU")
        return "cpu"
    return "cuda"


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    device = _pick_device()
    print(f"[embed] loading {MODEL_NAME} on {device}…")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
        model_kwargs={"torch_dtype": dtype},
        trust_remote_code=True,
    )
    return model


def embed_documents(texts: Sequence[str], batch_size: int = 8) -> list[list[float]]:
    if not texts:
        return []
    model = _model()
    vecs = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vecs.tolist()


def embed_query(text: str) -> list[float]:
    prompt = QUERY_INSTRUCTION + text
    vec = _model().encode(
        [prompt],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]
    return vec.tolist()


def embedding_dim() -> int:
    return EMBED_DIM
