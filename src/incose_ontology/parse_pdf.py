"""Parse a PDF into Block records using pypdf, page-by-page.

PDFs lack reliable structural metadata for arbitrary documents, so we treat
each page as a section. Better section recovery is possible per-document
(e.g. for the DDD Reference whose patterns are well-titled) but is out of
scope for the generic parser.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from .parse import Block


def _slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")


def parse_file(path: Path, start_order: int = 0) -> Iterator[Block]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chapter_no = _slug(path)
    chapter_title = path.stem.replace("_", " ").replace("-", " ").title()
    order = start_order

    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < 40:
            continue
        # Heuristic: collapse whitespace, split into paragraph-ish chunks on double newlines.
        text = re.sub(r"[ \t]+", " ", text)
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        section_no = f"p{i}"
        section_title = f"Page {i}"
        for para in paras:
            para = re.sub(r"\s+", " ", para)
            if len(para) < 40:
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
