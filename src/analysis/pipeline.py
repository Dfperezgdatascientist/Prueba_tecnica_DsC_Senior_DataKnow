"""Pipeline reproducible: datos → relación → backtesting → proyección → artefactos."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import forecasting as fc
from src.analysis.relationships import analyse_equipment, fit_relative_ls
from src.ingestion.loader import check_consistency, load_history, load_material
from src.utils.helpers import get_logger, load_config, path_for, save_json

log = get_logger("pipeline")
BLUE, ORANGE, GREY = "#2a6fbb", "#d9722e", "#6b7280"


def coverage_backtest(history: pd.DataFrame, bt: pd.DataFrame, methods: dict, cfg: dict) -> dict:
    """Cobertura real de los intervalos y error del costo de equipos, estimando todo solo con el pasado."""
    materials, equipments = cfg["data"]["materials"], cfg["data"]["equipments"]
    fcfg = cfg["forecast"]
    monthly = history.resample("MS").mean()
    chosen = bt[bt["metodo"] == bt["serie"].map(methods)]
    rows = []
    for origin, group in chosen.groupby("origen"):
        point = group.pivot(index="fecha", columns="serie", values="pred")[materials]
        past = history.loc[:origin + pd.offsets.MonthEnd(0)]
        paths = fc.simulate_materials(monthly.loc[:origin], point, 2000, fcfg["block_length"], fcfg["seed"])
        for eq in equipments:
            cols = cfg["_variables"][eq]
            fit = fit_relative_ls(past[cols], past[eq])
            resid = (past[eq] / fit.predict(past[cols]) - 1).to_numpy()
            model = {"coeficientes": fit.params.to_dict()}
            sims = fc.simulate_equipment(paths, materials, model, resid, fcfg["seed"])
            summary = fc.summarise(sims, point.index)
            for h, date in enumerate(point.index, start=1):
                # Se compara contra cada compra diaria observada en el mes.
                obs = history.loc[history.index.to_period("M") == date.to_period("M"), eq]
                s = summary.loc[date]
                rows.append({"eq": eq, "h": h,
                             "c80": obs.between(s.li80, s.ls80).mean(),
                             "c95": obs.between(s.li95, s.ls95).mean(),
                             "ape": float(np.mean(np.abs(s.central / obs - 1)) * 100)})
    table = pd.DataFrame(rows)
    by_h = table.groupby(["eq", "h"])[["ape", "c80", "c95"]].mean()
    return {eq: {str(h): {k: float(v) for k, v in row.items()} for h, row in by_h.loc[eq].iterrows()}
            for eq in equipments}


def make_figures(history, results, forecasts, bt, out) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "figure.dpi": 140, "font.size": 9})

    fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    for ax, col in zip(axes, history.columns, strict=True):
        ax.plot(history.index, history[col], color=BLUE, lw=0.9)
        ax.set_title(col, loc="left")
    fig.tight_layout()
    fig.savefig(out / "series.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for row, (eq, model) in zip(axes, results["modelos"].items(), strict=True):
        fitted = sum(history[m] * b for m, b in model["coeficientes"].items())
        row[0].scatter(fitted, history[eq], s=3, alpha=0.3, color=BLUE)
        row[0].plot([fitted.min(), fitted.max()], [fitted.min(), fitted.max()], color=GREY, lw=1)
        row[0].set(title=f"{eq}: observado vs. modelo", xlabel="Modelo", ylabel="Observado")
        row[1].hist((history[eq] / fitted - 1) * 100, bins=40, color=BLUE)
        row[1].set(title=f"{eq}: error relativo (%)", xlabel="%")
    fig.tight_layout()
    fig.savefig(out / "ajuste.png")
    plt.close(fig)

    series = sorted(bt["serie"].unique())
    fig, axes = plt.subplots(1, len(series), figsize=(10, 3.3))
    for ax, serie in zip(axes, series, strict=True):
        table = bt[bt["serie"] == serie].groupby(["metodo", "h"])["ape"].mean().unstack(0)
        winner = results["pronostico"]["metodos"][serie]
        ax.plot(table.index, table.drop(columns=winner), color=GREY, alpha=0.35, lw=0.8)
        ax.plot(table.index, table[winner], color=ORANGE, lw=2, label=winner)
        ax.set(title=f"Insumo {serie}", xlabel="Horizonte (meses)", ylabel="MAPE %")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "backtest.png")
    plt.close(fig)

    monthly = history.resample("MS").mean()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5))
    for ax, (eq, f) in zip(axes, forecasts.items(), strict=True):
        recent = monthly[eq].iloc[-48:]
        ax.plot(recent.index, recent, color=BLUE, label="Histórico (promedio mensual)")
        ax.fill_between(f.index, f.li95, f.ls95, color=ORANGE, alpha=0.15, label="IP 95%")
        ax.fill_between(f.index, f.li80, f.ls80, color=ORANGE, alpha=0.3, label="IP 80%")
        ax.plot(f.index, f.central, color=ORANGE, lw=2, label="Central")
        ax.set_title(eq, loc="left")
        ax.set_ylim(top=max(recent.max(), f.ls95.max()) * 1.25)
        ax.legend(frameon=False, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(out / "proyeccion.png")
    plt.close(fig)


def run_pipeline() -> dict:
    cfg = dict(load_config())
    materials, equipments = cfg["data"]["materials"], cfg["data"]["equipments"]
    fcfg, out = cfg["forecast"], path_for("outputs")

    history = load_history()
    sources, quality = {}, {}
    for name in materials:
        sources[name], quality[name] = load_material(name)
    results = {
        "datos": {"historico": {"filas": len(history), "desde": str(history.index.min().date()),
                                "hasta": str(history.index.max().date())},
                  "calidad": quality, "consistencia": check_consistency(history, sources)},
        "modelos": {eq: analyse_equipment(history, eq, materials, cfg["modeling"]) for eq in equipments},
    }
    log.info("Relaciones estimadas")

    daily = history[materials]
    bt = fc.backtest(daily, fcfg["horizon_months"], fcfg["backtest_start"])
    methods = fc.select_methods(bt, fcfg["improvement_required"])
    point = fc.point_forecast(daily, methods, fcfg["horizon_months"])
    monthly = daily.resample("MS").mean()
    paths = fc.simulate_materials(monthly, point, fcfg["n_simulations"], fcfg["block_length"], fcfg["seed"])

    forecasts = {}
    for eq in equipments:
        model = results["modelos"][eq]
        fitted = sum(history[m] * b for m, b in model["coeficientes"].items())
        sims = fc.simulate_equipment(paths, materials, model, (history[eq] / fitted - 1).to_numpy(), fcfg["seed"])
        forecasts[eq] = fc.summarise(sims, point.index)

    cfg["_variables"] = {eq: results["modelos"][eq]["variables"] for eq in equipments}
    # Validación posterior: datos de insumos publicados después del corte del histórico.
    cutoff = history.index.max()
    posterior = {}
    for i, name in enumerate(materials):
        later = fc.to_monthly(sources[name][sources[name].index > cutoff])
        band = fc.summarise(paths[:, :, i], point.index)
        for date, value in later.items():
            if date in band.index:
                s = band.loc[date]
                posterior.setdefault(name, []).append({
                    "mes": date.strftime("%Y-%m"), "real": float(value), "central": float(s.central),
                    "error_pct": float((s.central / value - 1) * 100), "dentro_80": bool(s.li80 <= value <= s.ls80),
                    "meses_completos": bool(sources[name].index.max() >= date + pd.offsets.BMonthEnd(0))})

    scores = bt.groupby(["serie", "metodo"])["ape"].mean()
    results["pronostico"] = {
        "horizonte_meses": fcfg["horizon_months"],
        "metodos": methods,
        "backtest_mape": {s: scores.loc[s].sort_values().to_dict() for s in materials},
        "backtest_mape_horizonte": {
            s: bt[(bt.serie == s) & (bt.metodo == methods[s])].groupby("h")["ape"].mean().to_dict()
            for s in materials},
        "origenes": int(bt["origen"].nunique()),
        "validacion_equipos": coverage_backtest(history, bt, methods, cfg),
        "validacion_posterior": posterior,
        "insumos": {m: fc.summarise(paths[:, :, i], point.index).rename(index=lambda d: d.strftime("%Y-%m"))
                    .to_dict(orient="index") for i, m in enumerate(materials)},
        "equipos": {eq: f.rename(index=lambda d: d.strftime("%Y-%m")).to_dict(orient="index")
                    for eq, f in forecasts.items()},
        "ultimo_observado": {c: float(history[c].iloc[-1]) for c in history.columns},
    }
    save_json(out / "results.json", results)
    pd.concat(forecasts, names=["equipo", "mes"]).round(2).to_csv(out / "proyeccion_equipos.csv")
    bt.to_csv(out / "backtest.csv", index=False)
    make_figures(history, results, forecasts, bt, out / "figures")
    log.info("Pipeline terminado")
    return results
