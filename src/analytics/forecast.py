"""Pronostico mensual de materias primas, backtesting e incertidumbre por simulacion.

Flujo: pronostico puntual de X, Y, Z -> trayectorias simuladas conjuntas (bootstrap por
bloques, conserva la correlacion) -> modelo del equipo (con incertidumbre de parametros y
ruido de precio) -> intervalos.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.analytics.model import EquipmentModel

# Cada metodo recibe (mensual, ultimo_diario, horizonte) y devuelve un array (h, n_series).
Method = Callable[[pd.DataFrame, pd.Series, int], np.ndarray]


def naive(monthly: pd.DataFrame, last: pd.Series, horizon: int) -> np.ndarray:
    """Caminata aleatoria: el ultimo precio observado se mantiene."""
    return np.tile(last.to_numpy(), (horizon, 1))


def drift(monthly: pd.DataFrame, last: pd.Series, horizon: int) -> np.ndarray:
    """Caminata aleatoria con la tendencia logaritmica de los ultimos 5 anos."""
    slope = np.log(monthly.iloc[-61:]).diff().mean().to_numpy()
    return last.to_numpy() * np.exp(np.outer(np.arange(1, horizon + 1), slope))


def mean_reversion(monthly: pd.DataFrame, last: pd.Series, horizon: int) -> np.ndarray:
    """AR(1) en logaritmos sobre una ventana de 10 anos (reversion a la media)."""
    out = np.empty((horizon, monthly.shape[1]))
    for j, column in enumerate(monthly):
        z = np.log(monthly[column].iloc[-120:].to_numpy())
        phi, const = np.polyfit(z[:-1], z[1:], 1)
        phi = float(np.clip(phi, 0.0, 0.999))
        mu = const / (1 - phi) if phi < 0.995 else z.mean()
        steps = phi ** np.arange(1, horizon + 1)
        out[:, j] = np.exp(mu + steps * (np.log(last[column]) - mu))
    return out


def damped_trend(monthly: pd.DataFrame, last: pd.Series, horizon: int) -> np.ndarray:
    """Suavizacion exponencial con tendencia amortiguada."""
    columns = []
    for column in monthly:
        model = ExponentialSmoothing(np.log(monthly[column].to_numpy()), trend="add",
                                     damped_trend=True, initialization_method="estimated")
        columns.append(np.exp(model.fit().forecast(horizon)))
    return np.column_stack(columns)


def arima(monthly: pd.DataFrame, last: pd.Series, horizon: int) -> np.ndarray:
    """ARIMA(1,1,1) sobre el logaritmo del precio."""
    columns = []
    for column in monthly:
        fit = ARIMA(np.log(monthly[column].to_numpy()), order=(1, 1, 1)).fit()
        columns.append(np.exp(fit.forecast(horizon)))
    return np.column_stack(columns)


def var_returns(monthly: pd.DataFrame, last: pd.Series, horizon: int) -> np.ndarray:
    """VAR(1) multivariado sobre retornos logaritmicos."""
    returns = np.log(monthly).diff().dropna().to_numpy()
    fit = VAR(returns).fit(1)
    path = fit.forecast(returns[-1:], horizon)
    return monthly.iloc[-1].to_numpy() * np.exp(np.cumsum(path, axis=0))


METHODS: dict[str, Method] = {
    "naive": naive,
    "drift": drift,
    "mean_reversion": mean_reversion,
    "damped_trend": damped_trend,
    "arima": arima,
    "var": var_returns,
}


def monthly_average(daily: pd.DataFrame) -> pd.DataFrame:
    """Promedio mensual (base habitual de presupuesto y compra)."""
    return daily.resample("ME").mean().dropna()


def backtest(daily: pd.DataFrame, horizon: int, start: str) -> pd.DataFrame:
    """Origen movil mensual: error porcentual por metodo, serie, origen y horizonte."""
    monthly = monthly_average(daily)
    rows = []
    for origin in monthly.index[(monthly.index >= start)][:-1]:
        past_daily = daily.loc[:origin]
        past = monthly.loc[:origin]
        future = monthly.loc[monthly.index > origin].iloc[:horizon]
        for name, method in METHODS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prediction = method(past, past_daily.iloc[-1], horizon)[: len(future)]
            for j, column in enumerate(monthly):
                for h, (date, actual) in enumerate(future[column].items()):
                    rows.append((name, column, origin, date, h + 1, actual, prediction[h, j]))
    result = pd.DataFrame(rows, columns=["method", "series", "origin", "date", "h",
                                         "actual", "forecast"])
    result["ape"] = (result["forecast"] / result["actual"] - 1).abs() * 100
    return result


def select_methods(results: pd.DataFrame, selection_end: str) -> dict[str, str]:
    """Elige por serie el metodo con menor MAPE usando solo el periodo de seleccion."""
    window = results[results["date"] <= selection_end]
    table = window.groupby(["series", "method"])["ape"].mean()
    return {series: table.loc[series].idxmin() for series in table.index.levels[0]}


def point_forecast(daily: pd.DataFrame, methods: dict[str, str], horizon: int) -> pd.DataFrame:
    """Pronostico puntual usando el metodo elegido para cada serie."""
    monthly = monthly_average(daily)
    index = pd.date_range(monthly.index[-1], periods=horizon + 1, freq="ME")[1:]
    out = pd.DataFrame(index=index.rename("Date"))
    for column in monthly:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = METHODS[methods[column]](monthly, daily.iloc[-1], horizon)
        out[column] = values[:, monthly.columns.get_loc(column)]
    return out


def simulate_prices(daily: pd.DataFrame, point: pd.DataFrame, n_sims: int, block: int,
                    seed: int) -> np.ndarray:
    """Trayectorias (sims, h, series) alrededor del pronostico puntual.

    Se remuestrean bloques de errores historicos de la caminata aleatoria mensual. El
    primer paso se mide desde el ultimo dato diario, igual que en el pronostico.
    """
    rng = np.random.default_rng(seed)
    monthly = monthly_average(daily)
    log_monthly = np.log(monthly)
    month_end = np.log(daily.resample("ME").last().dropna())
    first = (log_monthly - month_end.shift(1)).dropna().to_numpy()
    steps = log_monthly.diff().dropna().to_numpy()      # alineado con `first`
    horizon, size = len(point), len(steps)
    block = min(block, horizon, size)
    n_blocks = int(np.ceil(horizon / block))
    starts = rng.integers(0, size - block + 1, size=(n_sims, n_blocks))
    index = (starts[:, :, None] + np.arange(block)).reshape(n_sims, -1)[:, :horizon]
    shocks = steps[index]
    shocks[:, 0, :] = first[index[:, 0]]
    shocks -= np.median(shocks.reshape(-1, shocks.shape[-1]), axis=0)  # sin tendencia extra
    return point.to_numpy()[None] * np.exp(np.cumsum(shocks, axis=1))


def simulate_equipment(model: EquipmentModel, paths: np.ndarray, columns: list[str], seed: int,
                       single_purchase: bool = False, days_per_month: int = 21) -> np.ndarray:
    """Precios simulados (sims, h) del equipo.

    `single_purchase=True` usa el ruido de una compra individual; en caso contrario, el
    del promedio de `days_per_month` cotizaciones.
    """
    rng = np.random.default_rng(seed + 1)
    n_sims, horizon, _ = paths.shape
    mean = np.r_[model.intercept, model.coefficients]
    betas = rng.multivariate_normal(mean, np.array(model.covariance), size=n_sims,
                                    check_valid="ignore")
    idx = [columns.index(f) for f in model.features]
    price = betas[:, :1] + np.einsum("shf,sf->sh", paths[:, :, idx], betas[:, 1:])
    draws = 1 if single_purchase else days_per_month
    residuals = np.array(model.relative_residuals)
    noise = rng.choice(residuals, size=(n_sims, horizon, draws)).mean(axis=2)
    return price * (1 + noise)


def summarize(samples: np.ndarray, index: pd.DatetimeIndex, levels: list[float]) -> pd.DataFrame:
    """Mediana, media e intervalos centrales por mes."""
    table = pd.DataFrame(index=index.rename("Date"))
    table["p50"] = np.median(samples, axis=0)
    table["mean"] = samples.mean(axis=0)
    for level in levels:
        tail = (1 - level) / 2
        tag = int(round(level * 100))
        table[f"low{tag}"] = np.quantile(samples, tail, axis=0)
        table[f"high{tag}"] = np.quantile(samples, 1 - tail, axis=0)
    return table


def interval_coverage(daily: pd.DataFrame, models: list[EquipmentModel], actual: pd.DataFrame,
                      methods: dict[str, str], config: dict, start: str) -> pd.DataFrame:
    """Calibracion: proporcion de valores reales dentro del intervalo, por horizonte.

    La trayectoria de materias primas usa solo datos previos al origen; los coeficientes
    del equipo son los finales (son estables en el tiempo, ver diagnostico).
    """
    monthly_actual = actual.resample("ME").mean().dropna()
    horizon = config["horizon_months"]
    rows = []
    for origin in monthly_actual.index[monthly_actual.index >= start][:-1:2]:
        past = daily.loc[:origin]
        point = point_forecast(past, methods, horizon)
        paths = simulate_prices(past, point, 1000, config["block_months"], config["seed"])
        for model in models:
            sims = simulate_equipment(model, paths, list(daily.columns), config["seed"])
            table = summarize(sims, point.index, config["interval_levels"])
            joined = table.join(monthly_actual[model.target], how="inner")
            for h, (_, row) in enumerate(joined.iterrows(), start=1):
                real = row[model.target]
                rows.append({"target": model.target, "h": h,
                             "ape": abs(row["p50"] / real - 1) * 100,
                             "in80": row["low80"] <= real <= row["high80"],
                             "in95": row["low95"] <= real <= row["high95"]})
    return pd.DataFrame(rows)
