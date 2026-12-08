"""Almacén vectorial mínimo (similitud coseno) persistido en disco."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.chunking.chunker import Chunk


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("Debe haber un vector por fragmento")
        self.vectors, self.chunks = vectors, chunks

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[float, Chunk]]:
        scores = self.vectors @ query
        order = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False)
        np.savez_compressed(path, vectors=self.vectors, meta=np.array(meta))

    @classmethod
    def load(cls, path: Path) -> VectorStore:
        data = np.load(path, allow_pickle=False)
        return cls(data["vectors"], [Chunk(**c) for c in json.loads(str(data["meta"]))])
