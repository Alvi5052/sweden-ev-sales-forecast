"""Forecast models, back-test, error measures and a simple stock simulation."""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per process; backtest() uses several processes

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

LEAD_TIME = 3  # months between placing an order and receiving the goods


# ---------- models: each takes history (months x regions) and returns 3 months ahead ----------

def same_month_last_year(history):
    """Baseline 1: December 2025 = December 2024."""
    return history.iloc[-12:].iloc[:LEAD_TIME].to_numpy(float)


def last_year_with_growth(history):
    """Baseline 2: same month last year x growth of the last 12 months over the 12 before."""
    growth = (history.iloc[-12:].sum() + 1) / (history.iloc[-24:-12].sum() + 1)
    return same_month_last_year(history) * growth.to_numpy()


def ets(history):
    """Exponential smoothing with a damped trend and 12-month seasonality, on the log scale."""
    out = {}
    for region in history:
        y = np.log1p(history[region].to_numpy(float))
        fit = ExponentialSmoothing(
            y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12
        ).fit()
        out[region] = np.expm1(fit.forecast(LEAD_TIME))
    return pd.DataFrame(out).to_numpy()


def arima(history):
    """Seasonal ARIMA (0,1,1)(0,1,1)12, the classic 'airline' model, on the log scale."""
    out = {}
    for region in history:
        y = np.log1p(history[region].to_numpy(float))
        fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
        out[region] = np.expm1(fit.forecast(LEAD_TIME))
    return pd.DataFrame(out).to_numpy()


def _features(values, origin, step):
    """What is known at month `origin` when forecasting `step` months ahead (all regions)."""
    past_year = values[origin - 11 : origin + 1]
    level = past_year.mean(axis=0) + 1
    year_before = values[origin - 23 : origin - 11].mean(axis=0) + 1
    columns = {f"lag_{k}": np.log((values[origin - k] + 1) / level) for k in range(6)}
    columns["same_month_last_year"] = np.log((values[origin + step - 12] + 1) / level)
    columns["last_3_months"] = np.log((values[origin - 2 : origin + 1].mean(axis=0) + 1) / level)
    columns["yearly_growth"] = np.log(level / year_before)
    columns["step"] = np.full(values.shape[1], step)
    return pd.DataFrame(columns), level


# Picked with tune.py, using the check period only.
LIGHTGBM_SETTINGS = {"n_estimators": 300, "num_leaves": 7, "min_child_samples": 80}


def lightgbm(history, settings=None):
    """One gradient-boosted tree model trained on all regions together.

    Trees cannot predict above what they have seen, so the target is the
    change against the region's own 12-month average, not the raw number.
    """
    values = history.to_numpy(float)
    first_month = history.index[0].month
    last = len(values) - 1

    def table(origin, step):
        x, level = _features(values, origin, step)
        x["month"] = (first_month - 1 + origin + step) % 12 + 1
        return x, level

    xs, ys = [], []
    for step in range(1, LEAD_TIME + 1):
        for origin in range(23, last - step + 1):  # the target month is never after `last`
            x, level = table(origin, step)
            xs.append(x)
            ys.append(np.log((values[origin + step] + 1) / level))
    model = lgb.LGBMRegressor(
        **(settings or LIGHTGBM_SETTINGS), learning_rate=0.03,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=1, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1,
    ).fit(pd.concat(xs), np.concatenate(ys))

    out = []
    for step in range(1, LEAD_TIME + 1):
        x, level = table(last, step)
        out.append(np.exp(model.predict(x)) * level - 1)
    return np.array(out)


MODELS = {
    "Same month last year": same_month_last_year,
    "Last year x growth": last_year_with_growth,
    "ETS": ets,
    "ARIMA": arima,
    "LightGBM": lightgbm,
}


def forecast(name, history):
    """Forecast table for the next 3 months. Negative forecasts become zero."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = np.clip(MODELS[name](history), 0, None)
    months = pd.period_range(history.index[-1] + 1, periods=LEAD_TIME, freq="M")
    return pd.DataFrame(values, index=months, columns=history.columns)


# ---------- back-test ----------

def load(path):
    df = pd.read_csv(path)
    wide = df.pivot(index="month", columns="region", values="registrations")
    wide.index = pd.PeriodIndex(wide.index, freq="M")
    if wide.isna().any().any():
        raise ValueError("Some region-months are missing")
    return wide.sort_index()


def _forecast_from(data, origin):
    """All models' forecasts made at the end of month `origin`."""
    history = data.loc[:origin]  # nothing after the origin is passed to a model
    rows = []
    for name in MODELS:
        f = forecast(name, history).stack().rename("forecast").reset_index()
        f.columns = ["month", "region", "forecast"]
        rows.append(f.assign(model=name, origin=origin))
    return pd.concat(rows)


def backtest(data, origins):
    """At each origin, use only data up to that month and forecast the next 3 months."""
    with ProcessPoolExecutor() as pool:
        out = pd.concat(pool.map(partial(_forecast_from, data), origins), ignore_index=True)
    actual = data.stack().rename("actual").reset_index()
    actual.columns = ["month", "region", "actual"]
    out = out.merge(actual, on=["month", "region"], how="left", validate="many_to_one")
    out["step"] = [(m - o).n for m, o in zip(out["month"], out["origin"])]
    return out


def score(results):
    """Error % = total absolute error / total actual (WAPE). Bias % > 0 = forecast too high."""
    g = results.assign(
        error=(results["forecast"] - results["actual"]).abs(),
        diff=results["forecast"] - results["actual"],
    ).groupby("model")[["error", "diff", "actual"]].sum()
    return pd.DataFrame({
        "error_pct": 100 * g["error"] / g["actual"],
        "bias_pct": 100 * g["diff"] / g["actual"],
    }).sort_values("error_pct")


# ---------- what the forecast means for import orders ----------

def _three_month_sums(results, share):
    return results.groupby("origin")[["forecast", "actual"]].sum() * share


def planned_safety_stock(past_results, share=0.05, z=1.28):
    """z x the spread of this model's past 3-month errors (1.28 aims at about 90% of cycles)."""
    past = _three_month_sums(past_results, share)
    return z * (past["forecast"] - past["actual"]).std()


def simulate_stock(results, safety, share=0.05):
    """Monthly ordering with a 3-month lead time, for an imaginary importer.

    Each month: order up to (3-month forecast + safety stock). Demand that
    cannot be met is delivered late, from the next arrival.
    """
    first = results["origin"].min()
    start = results[results["origin"] == first].set_index("month")["forecast"] * share
    stock = safety + start.iloc[0]  # on hand for the first month
    pipeline = [start.iloc[1]]      # arrives in the second month
    plan = _three_month_sums(results, share)
    next_actual = results[results["step"] == 1].set_index("origin")["actual"] * share
    rows = []
    for origin in plan.index:
        target = plan.loc[origin, "forecast"] + safety
        order = max(0.0, target - stock - sum(pipeline))
        pipeline.append(order)      # arrives at the start of month origin + 3
        demand = next_actual[origin]
        on_time = min(demand, max(0.0, stock))  # negative stock = cars still owed
        stock -= demand
        rows.append((origin + 1, order, demand, on_time, max(0.0, stock)))
        stock += pipeline.pop(0)    # next month's arrival
    log = pd.DataFrame(rows, columns=["month", "order", "demand", "on_time", "end_stock"])
    return {
        "safety_stock": safety,
        "avg_end_stock": log["end_stock"].mean(),
        "served_on_time_pct": 100 * log["on_time"].sum() / log["demand"].sum(),
    }, log


def stock_needed(results, share=0.05, goal_pct=98.0):
    """Looking back: the smallest buffer that would have served `goal_pct` on time."""
    demand = results[results["step"] == 1]["actual"].sum() * share
    low, high = -demand, demand
    for _ in range(50):
        middle = (low + high) / 2
        served = simulate_stock(results, middle, share)[0]["served_on_time_pct"]
        low, high = (low, middle) if served >= goal_pct else (middle, high)
    return simulate_stock(results, high, share)[0]
