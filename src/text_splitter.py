"""A short recursive character text splitter (same idea as LangChain's RecursiveCharacterTextSplitter)."""
from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def recursive_split(text: str, chunk_size: int = 300, separators: list[str] = SEPARATORS) -> list[str]:
    """Return text unchanged as one chunk if it fits; otherwise split on the coarsest separator and recurse."""
    if len(text) <= chunk_size:
        return [text]
    sep, rest = separators[0], separators[1:]
    parts = list(text) if sep == "" else text.split(sep)
    chunks, current = [], ""
    for part in parts:
        piece = part if not current else current + sep + part
        if len(piece) <= chunk_size:
            current = piece
            continue
        if current:
            chunks.append(current)
        if len(part) > chunk_size:
            chunks.extend(recursive_split(part, chunk_size, rest or [""]))
            current = ""
        else:
            current = part
    if current:
        chunks.append(current)
    return chunks
