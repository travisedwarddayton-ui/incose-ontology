"""Parse AsciiDoc (.adoc) files into Block records.

AsciiDoc heading levels: `=` (1) doc title, `==` (2), `===` (3), `====` (4)…
We ignore `include::` directives (arc42's master template uses them; we parse
the included files individually instead via parse_directory).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from .parse import Block

_HEADING = re.compile(r"^(=+)\s+(.+?)\s*$")
_INCLUDE = re.compile(r"^include::")
_LISTING_FENCE = re.compile(r"^(?:----+|\.\.\.\.+)\s*$")
_COMMENT = re.compile(r"^//")
_ATTR = re.compile(r"^:\w[\w-]*:")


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
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    chapter_no = _slug(path)
    chapter_title = path.stem.replace("_", " ").replace("-", " ").title()
    section_no = ""
    section_title = ""
    in_listing = False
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
        if _INCLUDE.match(ln) or _ATTR.match(ln) or _COMMENT.match(ln):
            continue
        if _LISTING_FENCE.match(ln):
            in_listing = not in_listing
            buf_lines.append(ln)
            continue
        if in_listing:
            buf_lines.append(ln)
            continue
        m = _HEADING.match(ln)
        if m:
            yield from flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            if level == 1:
                chapter_title = title
                section_no = ""
                section_title = ""
            else:
                section_no = f"H{level}"
                section_title = title
            continue
        buf_lines.append(ln)

    yield from flush()


def parse_directory(root: Path, glob: str = "**/*.adoc") -> Iterator[Block]:
    paths = sorted(
        p for p in root.glob(glob)
        if p.is_file() and not p.name.startswith("arc42-template")  # skip master include-only file
    )
    order = 0
    for p in paths:
        for b in parse_file(p, start_order=order):
            order = b.order
            yield b
