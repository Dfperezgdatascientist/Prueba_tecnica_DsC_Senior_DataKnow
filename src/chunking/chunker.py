"""Divide documentos Markdown en fragmentos que conservan su título como contexto."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    title: str
    text: str


def chunk_markdown(source: str, text: str, size: int = 700, overlap: int = 120) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Se requiere 0 <= overlap < size")
    chunks: list[Chunk] = []
    for section in re.split(r"(?m)^(?=#{1,3} )", text):
        section = section.strip()
        if not section:
            continue
        first, _, body = section.partition("\n")
        title = first.lstrip("# ").strip()
        body = body.strip()
        start = 0
        while start < len(body):
            end = min(start + size, len(body))
            if end < len(body):  # corta en salto de línea o espacio
                cut = max(body.rfind("\n", start, end), body.rfind(" ", start, end))
                if cut > start + size // 2:
                    end = cut
            chunks.append(Chunk(source, title, body[start:end].strip()))
            if end == len(body):
                break
            start = end - overlap
    return chunks
