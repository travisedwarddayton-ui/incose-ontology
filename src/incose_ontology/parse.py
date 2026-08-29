"""Parse the INCOSE SE Handbook EPUB into ordered (chapter, section, text) records.

EPUBs are zipped HTML — each chapter/section is its own xhtml file in spine order.
We walk the spine, classify each item by its first H1/H2/H3 heading, then emit a
flat stream of (chapter_no, chapter_title, section_no, section_title, para_text)
records preserving document order. Downstream this gets re-chunked by token
count, but section boundaries are honoured so retrieved chunks always carry
their semantic context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

CHAPTER_RE = re.compile(r"^\s*(?:Chapter\s+)?(\d{1,2})\b[.:\s]+(.+)$", re.I)
SECTION_RE = re.compile(r"^\s*(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\b[.:\s]+(.+)$")


@dataclass
class Block:
    """One paragraph or list item, tagged with its hierarchical context."""

    order: int
    chapter_no: str
    chapter_title: str
    section_no: str
    section_title: str
    text: str

    @property
    def section_path(self) -> str:
        parts = [p for p in (self.chapter_no, self.section_no) if p]
        head = " > ".join(parts) if parts else ""
        title_parts = [t for t in (self.chapter_title, self.section_title) if t]
        title = " / ".join(title_parts)
        return f"{head}  {title}".strip()


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _classify_heading(text: str) -> tuple[str, str] | None:
    """Return (number, title) if the text looks like a numbered heading."""
    text = _clean(text)
    if not text:
        return None
    m = SECTION_RE.match(text)
    if m:
        return m.group(1), _clean(m.group(2))
    m = CHAPTER_RE.match(text)
    if m:
        return m.group(1), _clean(m.group(2))
    return None


def parse_epub(path: Path) -> Iterator[Block]:
    book = epub.read_epub(str(path))
    chapter_no = ""
    chapter_title = ""
    section_no = ""
    section_title = ""
    order = 0

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
            text = _clean(el.get_text(" "))
            if not text:
                continue

            tag = el.name
            if tag in ("h1", "h2"):
                head = _classify_heading(text)
                if head and "." not in head[0]:
                    chapter_no, chapter_title = head
                    section_no, section_title = "", ""
                    continue
                if head:
                    section_no, section_title = head
                    continue
                # Unnumbered front/back matter heading — treat as chapter title.
                chapter_no = chapter_no or ""
                chapter_title = text
                section_no, section_title = "", ""
                continue
            if tag in ("h3", "h4"):
                head = _classify_heading(text)
                if head:
                    section_no, section_title = head
                    continue
                section_no = section_no or ""
                section_title = text
                continue

            if len(text) < 20:
                continue

            order += 1
            yield Block(
                order=order,
                chapter_no=chapter_no,
                chapter_title=chapter_title,
                section_no=section_no,
                section_title=section_title,
                text=text,
            )
