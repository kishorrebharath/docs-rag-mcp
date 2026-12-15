"""Split documents into overlapping, heading-aware chunks for retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt", ".rst"}


@dataclass(frozen=True)
class Chunk:
    """A piece of a source document, small enough to rank and quote."""

    source: str  # path relative to the indexed folder
    heading: str  # nearest Markdown heading above the chunk ("" if none)
    text: str
    position: int  # index of the chunk within its source file

    @property
    def chunk_id(self) -> str:
        return f"{self.source}#{self.position}"


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def _sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading, body) sections. Plain text is one section."""
    sections: list[tuple[str, str]] = []
    heading, lines = "", []
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            if any(l.strip() for l in lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = match.group(2).strip(), []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def chunk_text(
    text: str,
    source: str,
    max_words: int = 120,
    overlap_words: int = 20,
) -> list[Chunk]:
    """Chunk one document.

    Each Markdown section is split into windows of at most ``max_words`` words.
    Consecutive windows share ``overlap_words`` words, so an answer that falls
    on a boundary still appears whole in at least one chunk.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be >= 0 and smaller than max_words")

    chunks: list[Chunk] = []
    step = max_words - overlap_words
    for heading, body in _sections(text):
        words = body.split()
        start = 0
        while start < len(words):
            window = words[start : start + max_words]
            chunks.append(Chunk(source, heading, " ".join(window), len(chunks)))
            if start + max_words >= len(words):
                break
            start += step
    return chunks


def load_folder(folder: str | Path, **chunk_kwargs: int) -> list[Chunk]:
    """Read every supported file under ``folder`` (recursively) and chunk it."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Not a folder: {root}")

    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            source = path.relative_to(root).as_posix()
            chunks.extend(chunk_text(text, source, **chunk_kwargs))
    return chunks
