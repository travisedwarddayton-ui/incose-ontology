"""Parse Markdown files into Block records compatible with chunk.pack().

Each input file becomes one "chapter"; the chapter title is the first H1 or the
filename slug. Internal H2/H3 headings open sub-sections. Code fences are kept
inline so technical content survives — they're often where the engineering
substance lives.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Iterator

from .parse import Block

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_CODE_FENCE = re.compile(r"^```")


def _slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")


def _split_paragraphs(lines: list[str]) -> list[str]:
    paras: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if ln.strip() == "":
            if buf:
                paras.append(" ".join(buf).strip())
                buf = []
        else:
            buf.append(ln.rstrip())
    if buf:
        paras.append(" ".join(buf).strip())
    return [p for p in paras if p]


def parse_file(path: Path, start_order: int = 0) -> Iterator[Block]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    raw_lines = text.splitlines()

    # Strip Jekyll/Hugo front matter
    if raw_lines and raw_lines[0].strip() == "---":
        end = next((i for i in range(1, len(raw_lines)) if raw_lines[i].strip() == "---"), -1)
        if end > 0:
            raw_lines = raw_lines[end + 1 :]

    chapter_no = _slug(path)
    chapter_title = path.stem.replace("-", " ").replace("_", " ").title()
    section_no = ""
    section_title = ""

    in_code = False
    buf_lines: list[str] = []
    order = start_order

    def flush() -> Iterator[Block]:
        nonlocal order, buf_lines
        for para in _split_paragraphs(buf_lines):
            if len(para) < 20:
                continue
            order += 1
            yield Block(
                order=order,
                chapter_no=chapter_no,
                chapter_title=chapter_title,
                section_no=section_no,
                section_title=section_title,
                text=para,
            )
        buf_lines = []

    for ln in raw_lines:
        if _CODE_FENCE.match(ln):
            in_code = not in_code
            buf_lines.append(ln)
            continue
        if in_code:
            buf_lines.append(ln)
            continue
        m = _HEADING.match(ln)
        if m:
            yield from flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            if level == 1:
                # File-level title — replace the slug-derived one.
                chapter_title = title
                section_no = ""
                section_title = ""
            else:
                section_no = f"H{level}"
                section_title = title
            continue
        buf_lines.append(ln)

    yield from flush()


def parse_directory(root: Path, glob: str = "**/*.md") -> Iterator[Block]:
    paths = sorted(p for p in root.glob(glob) if p.is_file())
    order = 0
    for p in paths:
        for b in parse_file(p, start_order=order):
            order = b.order
            yield b
