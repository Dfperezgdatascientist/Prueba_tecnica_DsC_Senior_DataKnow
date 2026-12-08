"""Memoria de corto plazo (diálogo) y de largo plazo (preferencias y hechos), persistida en JSON."""
from __future__ import annotations

import json
from pathlib import Path


class Memory:
    def __init__(self, path: Path | None = None, max_turns: int = 8) -> None:
        self.path, self.max_turns = path, max_turns
        self.turns: list[dict] = []
        self.facts: dict[str, object] = {}
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.turns, self.facts = data.get("turns", []), data.get("facts", {})

    def add(self, question: str, answer: str) -> None:
        self.turns = (self.turns + [{"pregunta": question, "respuesta": answer}])[-self.max_turns:]
        self._save()

    def remember(self, key: str, value: object) -> None:
        self.facts[key] = value
        self._save()

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"turns": self.turns, "facts": self.facts}, ensure_ascii=False),
                                 encoding="utf-8")
