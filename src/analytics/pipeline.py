"""Orquestacion reproducible: datos -> modelos -> pronostico -> reportes."""

from __future__ import annotations

import pandas as pd

from src.analytics import forecast as fc
from src.analytics import model as md
from src.analytics.plots import make_figures
from src.ingestion.loader import load_history, quality_report, read_price_csv
from src.utils.helpers import get_logger, load_config, resolve, save_json

logger = get_logger("pipeline")


def run_pipeline() -> dict:
    """Ejecuta el analisis completo y guarda los resultados."""
    config = load_config()
    raw = resolve(config["paths"]["raw"])
    processed = resolve(config["paths"]["processed"])
    tables = resolve(config["paths"]["reports"]) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    commodities, targets = config["data"]["commodities"], config["data"]["equipment"]
    settings, splits = config["forecast"], config["model"]["cv_splits"]

    history = load_history(raw)
    quality = quality_report(raw)

    models, searches, comparisons, significance, yearly = [], [], [], [], []
    for target in targets:
        logger.info("Modelando %s", target)
        search = md.subset_search(history, target, commodities, splits)
        features = md.select_features(search, config["model"]["parsimony_tolerance"])
        models.append(md.fit_final_model(history, target, features, splits))
        searches.append(search.assign(target=target))
        comparisons.append(md.compare_algorithms(history, target, features, splits)
                           .assign(target=target))
        significance.append(md.significance_table(history, target, commodities))
        yearly.append(md.yearly_coefficients(history, target, commodities))

    daily = history[commodities]
    logger.info("Backtesting de materias primas")
    results = fc.backtest(daily, settings["horizon_months"], settings["backtest_start"])
    methods = fc.select_methods(results, settings["selection_end"])
    test = results[results["origin"] > settings["selection_end"]]
    mape_test = test.groupby(["series", "method", "h"])["ape"].mean().reset_index()

    point = fc.point_forecast(daily, methods, settings["horizon_months"])
    paths = fc.simulate_prices(daily, point, settings["simulations"],
                               settings["block_months"], settings["seed"])
    forecasts = []
    for j, column in enumerate(commodities):
        forecasts.append(fc.summarize(paths[:, :, j], point.index, settings["interval_levels"])
                         .assign(series=column, kind="materia prima"))
    for model in models:
        for kind, single in (("promedio mensual", False), ("compra individual", True)):
            sims = fc.simulate_equipment(model, paths, commodities, settings["seed"], single)
            forecasts.append(fc.summarize(sims, point.index, settings["interval_levels"])
                             .assign(series=model.target, kind=kind))
    forecast_table = pd.concat(forecasts).reset_index()

    logger.info("Calibracion de intervalos")
    coverage = fc.interval_coverage(daily, models, history[targets], methods, settings,
                                    "2020-01-31")
    coverage_table = coverage.groupby(["target", "h"])[["ape", "in80", "in95"]].mean()

    # Contraste externo: X tiene datos posteriores al origen, que el modelo nunca vio.
    x_full = read_price_csv(raw / "X.csv").resample("ME").mean()
    holdout = point[["Price_X"]].join(x_full.rename("actual"), how="inner")
    holdout = holdout[holdout.index <= "2024-03-31"]
    x_table = forecast_table[forecast_table["series"] == "Price_X"].set_index("Date")
    holdout = holdout.join(x_table[["low80", "high80", "low95", "high95"]])
    holdout["ape"] = (holdout["Price_X"] / holdout["actual"] - 1).abs() * 100

    outputs = {
        "subset_search": pd.concat(searches),
        "model_comparison": pd.concat(comparisons),
        "significance": pd.concat(significance),
        "yearly_coefficients": pd.concat(yearly),
        "backtest_mape_test": mape_test,
        "coverage": coverage_table.reset_index(),
        "forecast": forecast_table,
        "holdout_x": holdout.reset_index(),
    }
    for name, frame in outputs.items():
        frame.to_csv(tables / f"{name}.csv", index=False, float_format="%.6g")

    summary = {
        "quality": quality,
        "forecast_origin": str(history.index.max().date()),
        "horizon_months": settings["horizon_months"],
        "methods": methods,
        "models": [m.to_dict() for m in models],
        "last_prices": history.iloc[-1].round(2).to_dict(),
    }
    save_json(summary, processed / "results.json")
    make_figures(history, models, outputs, resolve(config["paths"]["reports"]) / "figures")
    write_findings(summary, outputs, resolve(config["paths"]["knowledge"]) / "hallazgos.md")
    logger.info("Pipeline finalizado")
    return summary


def write_findings(summary: dict, outputs: dict, path) -> None:
    """Genera el documento de hallazgos que alimenta la base de conocimiento del agente."""
    lines = ["# Hallazgos del analisis (generado automaticamente)", "",
             f"Datos hasta {summary['forecast_origin']}. Horizonte: "
             f"{summary['horizon_months']} meses.", ""]
    for model in summary["models"]:
        terms = " + ".join(f"{c:.4f} x {f}" for f, c in
                           zip(model["features"], model["coefficients"], strict=True))
        m = model["metrics"]
        excluded = {"Price_X", "Price_Y", "Price_Z"} - set(model["features"])
        lines += [f"## Modelo de {model['target']}",
                  f"Formula: {model['target']} = {model['intercept']:.3f} + {terms}.",
                  f"Variables descartadas: {', '.join(sorted(excluded)) or 'ninguna'}.",
                  f"R2 {m['r2']:.4f}; MAPE en validacion temporal {m['cv_mape']:.2f}%; "
                  f"error relativo central 98% entre {m['relative_error_p01']:.1%} y "
                  f"{m['relative_error_p99']:.1%}.", ""]
    lines += ["## Metodo de pronostico por materia prima", *[
        f"- {series}: {method}" for series, method in summary["methods"].items()], ""]
    table = outputs["forecast"]
    for target in [m["target"] for m in summary["models"]]:
        rows = table[(table["series"] == target) & (table["kind"] == "promedio mensual")]
        lines += [f"## Proyeccion mensual de {target} (mediana e intervalo 80%)", *[
            f"- {r.Date:%Y-%m}: {r.p50:.1f} [{r.low80:.1f}; {r.high80:.1f}]"
            for r in rows.itertuples()], ""]
    path.write_text("\n".join(lines), "utf-8")
