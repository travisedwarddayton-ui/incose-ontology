"""Cross-encoder reranker built on Qwen3-Reranker.

Loaded lazily on first call. Defaults to Qwen3-Reranker-0.6B so it can coexist
with the coder vLLM on the 4090; override via INCOSE_RERANKER env for 4B/8B.

Qwen3-Reranker is a *generative* relevance classifier — given a (query, doc)
pair it emits "yes" or "no". Relevance score = softmax over the (no, yes)
logits at the first decoded position.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get("INCOSE_RERANKER", "Qwen/Qwen3-Reranker-0.6B")

# Minimum free VRAM (GB) to load on GPU. 0.6B fp16 ≈ 1.5 GB; 4B ≈ 9 GB; 8B ≈ 17 GB.
_MIN_FREE_GB = {
    "Qwen/Qwen3-Reranker-0.6B": 2.5,
    "Qwen/Qwen3-Reranker-4B": 10.0,
    "Qwen/Qwen3-Reranker-8B": 18.0,
}

DEFAULT_INSTRUCTION = (
    "Given a systems engineering question about the INCOSE Systems Engineering "
    "Handbook, judge whether the passage contains information that materially "
    "helps answer it. Reply 'yes' if relevant, 'no' otherwise."
)


def _pick_device() -> str:
    if os.environ.get("INCOSE_FORCE_CPU") == "1":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    free, _ = torch.cuda.mem_get_info()
    threshold = _MIN_FREE_GB.get(MODEL_NAME, 4.0) * 1024**3
    if free < threshold:
        print(f"[reranker] only {free/1e9:.1f} GB free for {MODEL_NAME} — using CPU")
        return "cpu"
    return "cuda"


@lru_cache(maxsize=1)
def _load():
    device = _pick_device()
    print(f"[reranker] loading {MODEL_NAME} on {device}…")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device).eval()
    yes_id = tok("yes", add_special_tokens=False).input_ids[-1]
    no_id = tok("no", add_special_tokens=False).input_ids[-1]
    return tok, mdl, device, yes_id, no_id


def _format(query: str, document: str, instruction: str) -> str:
    return (
        "<|im_start|>system\n"
        f"{instruction}<|im_end|>\n"
        "<|im_start|>user\n"
        f"<Query>: {query}\n<Document>: {document}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@torch.inference_mode()
def rerank(
    query: str,
    documents: Sequence[str],
    instruction: str = DEFAULT_INSTRUCTION,
    batch_size: int = 8,
    max_length: int = 4096,
) -> list[float]:
    if not documents:
        return []
    tok, mdl, device, yes_id, no_id = _load()
    prompts = [_format(query, d, instruction) for d in documents]
    scores: list[float] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        logits = mdl(**enc).logits  # [B, T, V]
        last = enc["attention_mask"].sum(dim=1) - 1
        last_logits = logits[torch.arange(logits.size(0), device=device), last]
        pair = torch.stack([last_logits[:, no_id], last_logits[:, yes_id]], dim=-1)
        probs = torch.softmax(pair, dim=-1)[:, 1]
        scores.extend(probs.detach().float().cpu().tolist())
    return scores


def rerank_payloads(
    query: str,
    candidates: list[tuple[str, dict]],
    top_k: int | None = None,
    **kw,
) -> list[tuple[float, dict]]:
    """candidates = [(passage_text, payload), ...] → sorted [(score, payload), ...]."""
    if not candidates:
        return []
    texts = [c[0] for c in candidates]
    scores = rerank(query, texts, **kw)
    out = sorted(zip(scores, [c[1] for c in candidates]), key=lambda x: x[0], reverse=True)
    if top_k is not None:
        out = out[:top_k]
    return out
