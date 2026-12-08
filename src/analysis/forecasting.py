"""Pronóstico mensual de insumos, backtesting y simulación de costos de equipos."""
from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

BASELINE = "ingenuo"
Forecaster = Callable[[pd.Series, pd.Series, int], np.ndarray]


def _naive(m: pd.Series, d: pd.Series, h: int) -> np.ndarray:
    return np.repeat(m.iloc[-1], h)


def _last_close(m: pd.Series, d: pd.Series, h: int) -> np.ndarray:
    return np.repeat(d.iloc[-1], h)


def _drift(m: pd.Series, d: pd.Series, h: int) -> np.ndarray:
    window = np.log(m.iloc[-61:])
    slope = (window.iloc[-1] - window.iloc[0]) / (len(window) - 1)
    return m.iloc[-1] * np.exp(slope * np.arange(1, h + 1))


def _sma3(m: pd.Series, d: pd.Series, h: int) -> np.ndarray:
    return np.repeat(m.iloc[-3:].mean(), h)


def _ets(m: pd.Series, d: pd.Series, h: int) -> np.ndarray:
    fit = ExponentialSmoothing(np.log(m), trend="add", damped_trend=True).fit()
    return np.exp(np.asarray(fit.forecast(h)))


def _arima(order: tuple[int, int, int]) -> Forecaster:
    def run(m: pd.Series, d: pd.Series, h: int) -> np.ndarray:
        fit = ARIMA(np.log(m), order=order).fit()
        return np.exp(np.asarray(fit.forecast(h)))
    return run


METHODS: dict[str, Forecaster] = {
    BASELINE: _naive,
    "ultimo_cierre": _last_close,
    "deriva_5a": _drift,
    "media_movil_3m": _sma3,
    "ets_amortiguado": _ets,
    "arima_110": _arima((1, 1, 0)),
    "arima_011": _arima((0, 1, 1)),
}


def to_monthly(daily: pd.Series) -> pd.Series:
    return daily.resample("MS").mean().dropna()


def backtest(daily: pd.DataFrame, horizon: int, start: str) -> pd.DataFrame:
    """Validación con origen móvil: en cada mes solo se usa información disponible hasta entonces."""
    monthly = daily.resample("MS").mean()
    origins = monthly.index[(monthly.index >= pd.Timestamp(start))][:-1]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for origin in origins:
            hist_m = monthly.loc[:origin]
            hist_d = daily.loc[:origin + pd.offsets.MonthEnd(0)]
            actual = monthly.loc[monthly.index > origin].iloc[:horizon]
            preds = {(name, col): fn(hist_m[col], hist_d[col], horizon)
                     for col in daily.columns for name, fn in METHODS.items()}
            var_fit = VAR(np.log(hist_m).diff().dropna()).fit(1)
            var_path = var_fit.forecast(np.log(hist_m).diff().dropna().to_numpy()[-1:], horizon)
            for i, col in enumerate(daily.columns):
                preds[("var_1", col)] = hist_m[col].iloc[-1] * np.exp(np.cumsum(var_path[:, i]))
            for (name, col), pred in preds.items():
                for h, (date, value) in enumerate(actual[col].items(), start=1):
                    rows.append((origin, date, h, col, name, value, pred[h - 1]))
    out = pd.DataFrame(rows, columns=["origen", "fecha", "h", "serie", "metodo", "real", "pred"])
    out["ape"] = (out["pred"] / out["real"] - 1).abs() * 100
    return out


def select_methods(bt: pd.DataFrame, improvement: float) -> dict[str, str]:
    """Elige el mejor método por serie; exige superar al ingenuo por un margen mínimo."""
    score = bt.groupby(["serie", "metodo"])["ape"].mean()
    chosen = {}
    for serie in score.index.get_level_values(0).unique():
        s = score.loc[serie]
        best = s.idxmin()
        chosen[serie] = best if s[best] < s[BASELINE] * (1 - improvement) else BASELINE
    return chosen


def point_forecast(daily: pd.DataFrame, methods: dict[str, str], horizon: int) -> pd.DataFrame:
    monthly = daily.resample("MS").mean()
    index = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for col in daily.columns:
            if methods[col] == "var_1":
                diffs = np.log(monthly).diff().dropna()
                path = VAR(diffs).fit(1).forecast(diffs.to_numpy()[-1:], horizon)
                out[col] = monthly[col].iloc[-1] * np.exp(np.cumsum(path[:, daily.columns.get_loc(col)]))
            else:
                out[col] = METHODS[methods[col]](monthly[col], daily[col], horizon)
    return pd.DataFrame(out, index=index)


def simulate_materials(monthly: pd.DataFrame, point: pd.DataFrame, n: int, block: int, seed: int) -> np.ndarray:
    """Bootstrap por bloques de retornos conjuntos (conserva correlación entre insumos).

    Returns:
        Arreglo (simulaciones, horizonte, materiales) centrado en el pronóstico puntual.
    """
    returns = np.log(monthly[point.columns]).diff().dropna().to_numpy()
    returns = returns - returns.mean(axis=0)
    horizon = len(point)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(horizon / block))
    starts = rng.integers(0, len(returns) - block + 1, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :horizon]
    cumulative = np.cumsum(returns[idx], axis=1)
    cumulative -= np.median(cumulative, axis=0)  # la mediana coincide con el pronóstico puntual
    return point.to_numpy()[None, :, :] * np.exp(cumulative)


def simulate_equipment(paths: np.ndarray, materials: list[str], model: dict,
                       residuals: np.ndarray, seed: int) -> np.ndarray:
    """Precio de una compra: relación estimada por insumos × (1 + residuo histórico remuestreado)."""
    beta = np.array([model["coeficientes"].get(m, 0.0) for m in materials])
    noise = np.random.default_rng(seed).choice(residuals, size=paths.shape[:2])
    return (paths @ beta) * (1 + noise)


def summarise(sims: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    q = np.quantile(sims, [0.025, 0.10, 0.50, 0.90, 0.975], axis=0)
    return pd.DataFrame(q.T, index=index, columns=["li95", "li80", "central", "ls80", "ls95"])
