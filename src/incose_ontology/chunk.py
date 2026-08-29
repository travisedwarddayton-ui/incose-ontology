"""Pack parsed Blocks into ~CHUNK_TOKENS chunks, never crossing section boundaries.

If a single block exceeds the budget, it's split with sentence-boundary preference;
otherwise blocks within the same section are concatenated until the budget is hit.
Each chunk inherits its section_path so retrieval results stay traceable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Iterator

import tiktoken

from .config import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS
from .parse import Block

_ENC = tiktoken.get_encoding("cl100k_base")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass
class Chunk:
    chunk_id: str
    order: int
    chapter_no: str
    chapter_title: str
    section_no: str
    section_title: str
    section_path: str
    text: str
    token_count: int


def _tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _split_long(text: str, budget: int) -> list[str]:
    if _tokens(text) <= budget:
        return [text]
    sents = _SENT_SPLIT.split(text)
    out: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for s in sents:
        st = _tokens(s)
        if st > budget:
            if buf:
                out.append(" ".join(buf))
                buf, buf_tokens = [], 0
            ids = _ENC.encode(s)
            for i in range(0, len(ids), budget):
                out.append(_ENC.decode(ids[i : i + budget]))
            continue
        if buf_tokens + st > budget:
            out.append(" ".join(buf))
            buf, buf_tokens = [s], st
        else:
            buf.append(s)
            buf_tokens += st
    if buf:
        out.append(" ".join(buf))
    return out


def pack(blocks: Iterable[Block]) -> Iterator[Chunk]:
    bucket: list[Block] = []
    bucket_tokens = 0
    bucket_key: tuple[str, str] | None = None
    order = 0

    def flush(bucket: list[Block]) -> Iterator[Chunk]:
        nonlocal order
        if not bucket:
            return
        head = bucket[0]
        text = " ".join(b.text for b in bucket)
        for piece in _split_long(text, CHUNK_TOKENS):
            order += 1
            yield Chunk(
                chunk_id=f"c{order:06d}",
                order=order,
                chapter_no=head.chapter_no,
                chapter_title=head.chapter_title,
                section_no=head.section_no,
                section_title=head.section_title,
                section_path=head.section_path,
                text=piece,
                token_count=_tokens(piece),
            )

    for b in blocks:
        key = (b.chapter_no, b.section_no)
        bt = _tokens(b.text)
        if key != bucket_key or bucket_tokens + bt > CHUNK_TOKENS:
            yield from flush(bucket)
            bucket, bucket_tokens, bucket_key = [], 0, key
        bucket.append(b)
        bucket_tokens += bt
    yield from flush(bucket)
