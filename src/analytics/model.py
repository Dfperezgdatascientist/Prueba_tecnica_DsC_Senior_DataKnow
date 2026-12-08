"""Relacion materias primas -> equipos: seleccion de variables, ajuste y diagnostico."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller


@dataclass
class EquipmentModel:
    """Modelo lineal final, serializable a JSON."""

    target: str
    features: list[str]
    intercept: float
    coefficients: list[float]
    covariance: list[list[float]]       # (const, features), robusta HAC
    relative_residuals: list[float]     # y / y_hat - 1
    metrics: dict[str, float]

    def predict(self, prices: pd.DataFrame) -> np.ndarray:
        """Precio esperado del equipo dados los precios de materias primas."""
        return self.intercept + prices[self.features].to_numpy(float) @ np.array(self.coefficients)

    def to_dict(self) -> dict:
        return asdict(self)


def cross_validate(estimator, x: pd.DataFrame, y: pd.Series, splits: int) -> dict[str, float]:
    """Validacion temporal con ventana expansiva (nunca usa el futuro)."""
    errors, actuals = [], []
    for train, test in TimeSeriesSplit(n_splits=splits).split(x):
        estimator.fit(x.iloc[train], y.iloc[train])
        errors.append(y.iloc[test].to_numpy() - estimator.predict(x.iloc[test]))
        actuals.append(y.iloc[test].to_numpy())
    error, actual = np.concatenate(errors), np.concatenate(actuals)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "mape": float(np.mean(np.abs(error / actual)) * 100),
    }


def subset_search(data: pd.DataFrame, target: str, candidates: list[str], splits: int) -> pd.DataFrame:
    """Evalua todos los subconjuntos de variables con regresion lineal."""
    rows = []
    for size in range(1, len(candidates) + 1):
        for subset in combinations(candidates, size):
            metrics = cross_validate(LinearRegression(), data[list(subset)], data[target], splits)
            rows.append({"features": list(subset), "n_features": size, **metrics})
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


def select_features(search: pd.DataFrame, tolerance: float) -> list[str]:
    """Parsimonia: menor numero de variables dentro de `tolerance` del mejor RMSE."""
    limit = search["rmse"].min() * (1 + tolerance)
    eligible = search[search["rmse"] <= limit].sort_values(["n_features", "rmse"])
    return list(eligible.iloc[0]["features"])


def compare_algorithms(data: pd.DataFrame, target: str, features: list[str], splits: int) -> pd.DataFrame:
    """Compara familias de modelos fuera de muestra."""
    estimators = {
        "Lineal (variables seleccionadas)": (LinearRegression(), features),
        "Lineal (X, Y, Z)": (LinearRegression(), ["Price_X", "Price_Y", "Price_Z"]),
        "Lasso": (make_pipeline(StandardScaler(), LassoCV(cv=TimeSeriesSplit(5))),
                  ["Price_X", "Price_Y", "Price_Z"]),
        "Random Forest": (RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                                random_state=42, n_jobs=-1),
                          ["Price_X", "Price_Y", "Price_Z"]),
        "Gradient Boosting": (HistGradientBoostingRegressor(random_state=42),
                              ["Price_X", "Price_Y", "Price_Z"]),
    }
    rows = [{"model": name, **cross_validate(est, data[cols], data[target], splits)}
            for name, (est, cols) in estimators.items()]
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)


def fit_final_model(data: pd.DataFrame, target: str, features: list[str], splits: int) -> EquipmentModel:
    """Minimos cuadrados ponderados: el error crece en proporcion al precio.

    Pesos 1/y_hat^2 estimados en una primera etapa OLS; errores estandar HAC.
    """
    design = sm.add_constant(data[features])
    first = sm.OLS(data[target], design).fit()
    weights = 1.0 / first.fittedvalues**2
    result = sm.WLS(data[target], design, weights=weights).fit(
        cov_type="HAC", cov_kwds={"maxlags": 20}
    )
    fitted = result.predict(design)
    residual = data[target] - fitted
    metrics = {
        "r2": float(1 - residual.var() / data[target].var()),
        "mape_in_sample": float((residual / data[target]).abs().mean() * 100),
        "relative_error_p01": float((data[target] / fitted - 1).quantile(0.01)),
        "relative_error_p99": float((data[target] / fitted - 1).quantile(0.99)),
        "residual_autocorr_lag1": float(residual.autocorr(1)),
        # Residuos estacionarios implican cointegracion (la regresion en niveles no es espuria).
        "adf_pvalue_residuals": float(adfuller(residual / fitted, maxlag=20)[1]),
    }
    metrics |= {f"cv_{k}": v for k, v in
                cross_validate(LinearRegression(), data[features], data[target], splits).items()}
    return EquipmentModel(
        target=target,
        features=features,
        intercept=float(result.params["const"]),
        coefficients=[float(result.params[f]) for f in features],
        covariance=np.asarray(result.cov_params()).tolist(),
        relative_residuals=(data[target] / fitted - 1).round(6).tolist(),
        metrics=metrics,
    )


def significance_table(data: pd.DataFrame, target: str, candidates: list[str]) -> pd.DataFrame:
    """Coeficientes con todas las variables, en niveles y en cambios diarios (HAC)."""
    rows = []
    for view, frame in (("niveles", data), ("cambios diarios", data.diff().dropna())):
        result = sm.OLS(frame[target], sm.add_constant(frame[candidates])).fit(
            cov_type="HAC", cov_kwds={"maxlags": 20})
        low, high = result.conf_int()[0], result.conf_int()[1]
        rows += [{"target": target, "view": view, "feature": f, "coef": result.params[f],
                  "ci_low": low[f], "ci_high": high[f], "p_value": result.pvalues[f]}
                 for f in candidates]
    return pd.DataFrame(rows)


def yearly_coefficients(data: pd.DataFrame, target: str, candidates: list[str]) -> pd.DataFrame:
    """Estabilidad temporal de los coeficientes."""
    rows = []
    for year, group in data.groupby(data.index.year):
        model = LinearRegression().fit(group[candidates], group[target])
        rows.append({"target": target, "year": int(year),
                     **dict(zip(candidates, model.coef_, strict=True))})
    return pd.DataFrame(rows)
