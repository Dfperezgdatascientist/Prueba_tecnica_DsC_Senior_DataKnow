"""Recuperación de contexto relevante para una pregunta."""
from __future__ import annotations

from src.chunking.chunker import chunk_markdown
from src.embeddings.embedder import Embedder
from src.ingestion.loader import load_documents
from src.utils.helpers import load_config, path_for
from src.vectordb.vector_store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore | None = None, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.store = store or self.build_index()

    def build_index(self) -> VectorStore:
        cfg = load_config()["rag"]
        chunks = [c for d in load_documents()
                  for c in chunk_markdown(d["source"], d["text"], cfg["chunk_size"], cfg["chunk_overlap"])]
        if not chunks:
            raise ValueError("La base de conocimiento está vacía")
        store = VectorStore(self.embedder.encode([f"{c.title}\n{c.text}" for c in chunks]), chunks)
        store.save(path_for("index"))
        return store

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        top_k = top_k or load_config()["rag"]["top_k"]
        hits = self.store.search(self.embedder.encode([query])[0], top_k)
        return [{"fuente": c.source, "titulo": c.title, "texto": c.text, "score": round(s, 3)} for s, c in hits]
