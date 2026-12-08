"""Figuras del analisis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREEN, GRAY = "#2563a8", "#d9731a", "#2e8b57", "#777777"
NAMES = {"Price_X": "Materia prima X", "Price_Y": "Materia prima Y",
         "Price_Z": "Materia prima Z", "Price_Equipo1": "Equipo 1", "Price_Equipo2": "Equipo 2"}


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def make_figures(history: pd.DataFrame, models: list, outputs: dict, folder: Path) -> None:
    """Genera todas las figuras del informe."""
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})

    figure, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    for axis, column in zip(axes, history.columns, strict=True):
        axis.plot(history[column], color=BLUE, lw=0.9)
        axis.set_title(NAMES[column], loc="left")
    _save(figure, folder / "01_series.png")

    figure, axes = plt.subplots(2, 3, figsize=(10, 6))
    for i, target in enumerate(("Price_Equipo1", "Price_Equipo2")):
        for j, source in enumerate(("Price_X", "Price_Y", "Price_Z")):
            axes[i, j].scatter(history[source], history[target], s=3, alpha=0.3, color=BLUE)
            r = history[source].corr(history[target])
            axes[i, j].set(xlabel=NAMES[source], ylabel=NAMES[target], title=f"r = {r:.2f}")
    _save(figure, folder / "02_dispersion.png")

    figure, axes = plt.subplots(len(models), 2, figsize=(10, 6))
    for i, model in enumerate(models):
        fitted = pd.Series(model.predict(history), index=history.index)
        relative = (history[model.target] / fitted - 1) * 100
        axes[i, 0].plot(history[model.target], color=GRAY, lw=0.8, label="Real")
        axes[i, 0].plot(fitted, color=ORANGE, lw=0.6, label="Modelo")
        axes[i, 0].set_title(NAMES[model.target])
        axes[i, 0].legend()
        axes[i, 1].hist(relative, bins=40, color=BLUE)
        axes[i, 1].set_title("Error relativo (%)")
    _save(figure, folder / "03_ajuste.png")

    mape = outputs["backtest_mape_test"]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for axis, series in zip(axes, ("Price_X", "Price_Y", "Price_Z"), strict=True):
        pivot = mape[mape["series"] == series].pivot(index="h", columns="method", values="ape")
        for method in pivot:
            axis.plot(pivot.index, pivot[method], marker=".", label=method)
        axis.set(title=NAMES[series], xlabel="Horizonte (meses)", ylabel="MAPE prueba (%)")
    axes[0].legend(fontsize=7)
    _save(figure, folder / "04_backtest.png")

    table = outputs["forecast"]
    for target, file in (("Price_Equipo1", "05_pronostico_equipo1.png"),
                         ("Price_Equipo2", "06_pronostico_equipo2.png")):
        rows = table[(table["series"] == target) & (table["kind"] == "promedio mensual")]
        past = history[target].resample("ME").mean().iloc[-48:]
        figure, axis = plt.subplots(figsize=(9, 3.8))
        axis.plot(past, color=GRAY, label="Historico (promedio mensual)")
        axis.fill_between(rows["Date"], rows["low95"], rows["high95"], color=BLUE, alpha=0.15,
                          label="Intervalo 95%")
        axis.fill_between(rows["Date"], rows["low80"], rows["high80"], color=BLUE, alpha=0.30,
                          label="Intervalo 80%")
        axis.plot(rows["Date"], rows["p50"], color=ORANGE, marker=".", label="Mediana")
        axis.set_title(f"Proyeccion {NAMES[target]}", loc="left")
        axis.legend(loc="upper left")
        _save(figure, folder / file)

    holdout = outputs["holdout_x"]
    figure, axis = plt.subplots(figsize=(8, 3.4))
    axis.fill_between(holdout["Date"], holdout["low80"], holdout["high80"], color=BLUE,
                      alpha=0.25, label="Intervalo 80%")
    axis.plot(holdout["Date"], holdout["Price_X"], color=ORANGE, label="Pronostico")
    axis.plot(holdout["Date"], holdout["actual"], color=GREEN, marker="o", label="Real")
    axis.set_title("Contraste fuera de muestra: materia prima X", loc="left")
    axis.legend()
    _save(figure, folder / "07_holdout_x.png")
