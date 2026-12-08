"""Carga y validación de las fuentes (CSV heterogéneos y documentos de conocimiento)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.helpers import get_logger, load_config, path_for

log = get_logger("ingestion")

# Cada proveedor entrega su archivo con un formato distinto.
FORMATS = {
    "X": {"sep": ",", "decimal": ".", "date_format": "%Y-%m-%d"},
    "Y": {"sep": ";", "decimal": ",", "date_format": "%d/%m/%Y"},
    "Z": {"sep": ",", "decimal": ".", "date_format": "%Y-%m-%d"},
}


def load_material(name: str, raw_dir: Path | None = None) -> tuple[pd.Series, dict]:
    """Devuelve la serie limpia de una materia prima y su reporte de calidad."""
    fmt = FORMATS[name]
    raw_dir = raw_dir or path_for("raw")
    df = pd.read_csv(raw_dir / f"{name}.csv", sep=fmt["sep"], decimal=fmt["decimal"])
    missing_cols = {"Date", "Price"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"{name}.csv no tiene las columnas {missing_cols}")
    df["Date"] = pd.to_datetime(df["Date"], format=fmt["date_format"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    invalid = df["Date"].isna() | df["Price"].isna() | (df["Price"] <= 0)
    weekend = ~invalid & (df["Date"].dt.dayofweek > 4)
    clean = df[~invalid & ~weekend].drop_duplicates("Date", keep="first")
    series = clean.set_index("Date")["Price"].sort_index().rename(name)

    jump = np.log(series).diff()
    threshold = load_config()["data"]["spike_threshold"]
    spikes = series[(jump.abs() > threshold) & (jump.shift(-1).abs() > threshold)
                    & (np.sign(jump) != np.sign(jump.shift(-1)))]
    report = {
        "filas_originales": int(len(df)),
        "filas_limpias": int(len(series)),
        "invalidas": int(invalid.sum()),
        "fines_de_semana_excluidos": [str(d.date()) for d in df.loc[weekend, "Date"]],
        "duplicadas": int((~invalid & ~weekend).sum() - len(series)),
        "desde": str(series.index.min().date()),
        "hasta": str(series.index.max().date()),
        "pct_dias_sin_cambio": round(float((series.diff() == 0).mean() * 100), 1),
        "picos_aislados": {str(d.date()): round(float(v), 2) for d, v in spikes.items()},
    }
    log.info("Serie %s cargada: %s filas", name, len(series))
    return series, report


def load_history(raw_dir: Path | None = None) -> pd.DataFrame:
    """Histórico de equipos con columnas X, Y, Z, Equipo1, Equipo2."""
    raw_dir = raw_dir or path_for("raw")
    df = pd.read_csv(raw_dir / "historico_equipos.csv", parse_dates=["Date"])
    df = df.rename(columns=lambda c: c.replace("Price_", "")).set_index("Date").sort_index()
    if df.index.duplicated().any() or df.isna().any().any() or (df <= 0).any().any():
        raise ValueError("historico_equipos.csv tiene duplicados, nulos o precios no positivos")
    return df


def check_consistency(history: pd.DataFrame, materials: dict[str, pd.Series]) -> dict:
    """Compara los insumos del histórico contra las fuentes originales."""
    out = {}
    for name, series in materials.items():
        joined = history[[name]].join(series.rename("fuente"), how="left")
        diff = (joined[name] - joined["fuente"]).abs()
        out[name] = {"sin_fuente": int(joined["fuente"].isna().sum()), "diferencias": int((diff > 0.011).sum())}
    return out


def load_documents(folder: Path | None = None) -> list[dict]:
    """Documentos Markdown que alimentan el RAG."""
    folder = folder or path_for("knowledge")
    return [{"source": p.name, "text": p.read_text(encoding="utf-8")} for p in sorted(folder.glob("*.md"))]
