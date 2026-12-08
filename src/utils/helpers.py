"""Configuración, rutas y logging comunes."""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Lee ``config.yaml`` y las variables de ``.env`` (si existe)."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and value.strip() and not key.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def path_for(name: str) -> Path:
    """Devuelve la ruta absoluta declarada en ``paths.<name>``."""
    return ROOT / load_config()["paths"][name]


def get_logger(name: str) -> logging.Logger:
    """Logger que escribe en ``logs/app.log``."""
    logger = logging.getLogger("rag")
    if not logger.handlers:
        log_path = path_for("log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger.getChild(name)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def load_results() -> dict[str, Any]:
    """Resultados del pipeline analítico."""
    path = path_for("outputs") / "results.json"
    if not path.exists():
        raise FileNotFoundError("No hay resultados. Ejecuta primero: python main.py pipeline")
    return json.loads(path.read_text(encoding="utf-8"))
