"""Identificación de qué materias primas explican el precio de cada equipo."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller, coint


def cv_mape(model, x: pd.DataFrame, y: pd.Series, splits: int) -> float:
    """MAPE (%) con validación temporal de ventana creciente (sin fuga de futuro)."""
    errors = []
    for train, test in TimeSeriesSplit(n_splits=splits).split(x):
        model.fit(x.iloc[train], y.iloc[train])
        pred = model.predict(x.iloc[test])
        errors.append(np.mean(np.abs(pred / y.iloc[test].to_numpy() - 1)))
    return float(np.mean(errors) * 100)


def subset_search(df: pd.DataFrame, target: str, materials: list[str], splits: int) -> pd.DataFrame:
    rows = []
    for k in range(1, len(materials) + 1):
        for combo in combinations(materials, k):
            cols = list(combo)
            fit = sm.OLS(df[target], sm.add_constant(df[cols])).fit()
            rows.append({"variables": "+".join(cols), "n": k, "r2": fit.rsquared, "bic": fit.bic,
                         "cv_mape": cv_mape(LinearRegression(), df[cols], df[target], splits)})
    return pd.DataFrame(rows).sort_values("cv_mape").reset_index(drop=True)


def select_variables(table: pd.DataFrame, tolerance: float) -> list[str]:
    """Regla de parsimonia: el subconjunto más pequeño dentro de la tolerancia del mejor."""
    limit = table["cv_mape"].min() * (1 + tolerance)
    best = table[table["cv_mape"] <= limit].sort_values(["n", "cv_mape"]).iloc[0]
    return best["variables"].split("+")


def fit_relative_ls(x: pd.DataFrame, y: pd.Series, iterations: int = 4):
    """Mínimos cuadrados ponderados (1/ajuste²): apropiado cuando el error es proporcional al precio."""
    fit = sm.OLS(y, x).fit()
    for _ in range(iterations):
        fit = sm.WLS(y, x, weights=1.0 / np.square(fit.predict(x))).fit()
    return fit


def analyse_equipment(df: pd.DataFrame, target: str, materials: list[str], cfg: dict) -> dict:
    """Selección de variables, comparación de modelos y diagnóstico del modelo final."""
    table = subset_search(df, target, materials, cfg["cv_splits"])
    chosen = select_variables(table, cfg["parsimony_tolerance"])
    y = df[target]

    with_const = fit_relative_ls(sm.add_constant(df[chosen]), y)
    final = fit_relative_ls(df[chosen], y)
    fitted = final.predict(df[chosen])
    rel = y / fitted - 1
    hac = final.get_robustcov_results(cov_type="HAC", maxlags=20)
    ci = hac.conf_int(0.05)

    benchmarks = {
        "Lineal (variables elegidas)": cv_mape(LinearRegression(), df[chosen], y, cfg["cv_splits"]),
        "LassoCV (todas)": cv_mape(make_pipeline(StandardScaler(), LassoCV(cv=TimeSeriesSplit(5))),
                                   df[materials], y, cfg["cv_splits"]),
        "Random Forest": cv_mape(RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                                       random_state=42, n_jobs=-1),
                                 df[materials], y, cfg["cv_splits"]),
        "Gradient Boosting": cv_mape(HistGradientBoostingRegressor(random_state=42),
                                     df[materials], y, cfg["cv_splits"]),
    }
    yearly = {str(year): {c: float(v) for c, v in fit_relative_ls(g[chosen], g[target]).params.items()}
              for year, g in df.groupby(df.index.year)}
    monthly_returns = np.log(df.resample("MS").mean()).diff().dropna()

    return {
        "variables": chosen,
        "descartadas": [m for m in materials if m not in chosen],
        "coeficientes": {c: float(v) for c, v in final.params.items()},
        "ic95": {c: [float(ci[i, 0]), float(ci[i, 1])] for i, c in enumerate(chosen)},
        "intercepto_prueba": {"valor": float(with_const.params["const"]),
                              "p_valor": float(with_const.pvalues["const"])},
        "metricas": {
            "r2": float(1 - np.var(y - fitted) / np.var(y)),
            "mae": float(np.mean(np.abs(y - fitted))),
            "mape": float(np.mean(np.abs(rel)) * 100),
        },
        "residuo_relativo": {
            "desv": float(rel.std()), "min": float(rel.min()), "max": float(rel.max()),
            "autocorr_1": float(rel.autocorr()), "curtosis_exceso": float(rel.kurt()),
            "ljung_box_p": float(acorr_ljungbox(rel, lags=[10])["lb_pvalue"].iloc[0]),
        },
        "cointegracion_p": float(coint(y, df[chosen])[1]),
        "adf_precio_p": float(adfuller(y, result_object=False)[1]),
        "adf_residuo_p": float(adfuller(rel, result_object=False)[1]),
        "vif": {c: float(variance_inflation_factor(sm.add_constant(df[materials]).to_numpy(), i + 1))
                for i, c in enumerate(materials)},
        "correlacion_niveles": df[materials].corrwith(y).to_dict(),
        "correlacion_retornos_mensuales": monthly_returns[materials].corrwith(monthly_returns[target]).to_dict(),
        "subconjuntos": table.to_dict(orient="records"),
        "benchmarks_cv_mape": benchmarks,
        "coeficientes_por_anio": yearly,
    }
