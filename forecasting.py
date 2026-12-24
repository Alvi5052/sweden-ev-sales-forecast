"""Forecast models, back-test, error measures and a simple stock simulation."""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per process; backtest() uses several processes

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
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


def _features(values, origin, step, month):
    """What is known at month `origin` when forecasting `step` months ahead (all regions).

    Everything is measured against the region's own 12-month average, so that
    Stockholm and Gotland can be learned from together.
    """
    level = values[origin - 11 : origin + 1].mean(axis=0) + 1
    year_before = values[origin - 23 : origin - 11].mean(axis=0) + 1
    columns = {
        "last_month": np.log((values[origin] + 1) / level),
        "last_3_months": np.log((values[origin - 2 : origin + 1].mean(axis=0) + 1) / level),
        "same_month_last_year": np.log((values[origin + step - 12] + 1) / level),
        "yearly_growth": np.log(level / year_before),
    }
    for m in range(2, 13):  # January is the month with all zeros
        columns[f"month_{m}"] = np.full(values.shape[1], float(m == month))
    return pd.DataFrame(columns), level


def _learn(estimator, history):
    """Train one model per step (1, 2, 3 months ahead) on all regions together."""
    values = history.to_numpy(float)
    last = len(values) - 1
    out = []
    for step in range(1, LEAD_TIME + 1):
        def month(origin):
            return (history.index[0].month - 1 + origin + step) % 12 + 1

        xs, ys = [], []
        for origin in range(23, last - step + 1):  # the target month is never after `last`
            x, level = _features(values, origin, step, month(origin))
            xs.append(x)
            ys.append(np.log((values[origin + step] + 1) / level))
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(pd.concat(xs), np.concatenate(ys))
        x, level = _features(values, last, step, month(last))
        out.append(np.exp(model.predict(x)) * level - 1)
    return np.array(out)


# Picked with tune.py, using the check period only.
SETTINGS = {
    "Linear regression": {},
    "SVM": {"C": 0.01, "epsilon": 0.1},
    "KNN": {"n_neighbors": 160},
    "Decision tree": {"max_depth": 3, "min_samples_leaf": 40},
}


def linear_regression(history, **settings):
    """A weighted sum of the features."""
    return _learn(LinearRegression(**settings), history)


def svm(history, **settings):
    """Support vector regression: a smooth curve that ignores small misses."""
    return _learn(SVR(**settings), history)


def knn(history, **settings):
    """Average of the most similar past situations."""
    return _learn(KNeighborsRegressor(**settings), history)


def decision_tree(history, **settings):
    """A chain of yes/no questions about the features."""
    return _learn(DecisionTreeRegressor(random_state=1, **settings), history)


MODELS = {
    "Same month last year": same_month_last_year,
    "Last year x growth": last_year_with_growth,
    "ETS": ets,
    "ARIMA": arima,
    "Linear regression": linear_regression,
    "SVM": svm,
    "KNN": knn,
    "Decision tree": decision_tree,
}


def forecast(name, history):
    """Forecast table for the next 3 months. Negative forecasts become zero."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = np.clip(MODELS[name](history, **SETTINGS.get(name, {})), 0, None)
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


# ---------- K-means: which counties behave alike ----------

def county_groups(data, groups=3):
    """Group counties by size, growth and how jumpy sales are, over the last 24 months."""
    counties = data.drop(columns="Sweden").iloc[-24:]
    table = pd.DataFrame({
        "cars_per_month": counties.iloc[-12:].mean(),
        "growth_pct": 100 * (counties.iloc[-12:].sum() / counties.iloc[:12].sum() - 1),
        "jumpiness_pct": 100 * counties.std() / counties.mean(),
    })
    x = table.assign(cars_per_month=np.log(table["cars_per_month"]))  # so Stockholm does not dominate
    labels = KMeans(groups, n_init=20, random_state=1).fit_predict(StandardScaler().fit_transform(x))
    # Name the groups A, B, C from the largest average size to the smallest.
    order = table.groupby(labels)["cars_per_month"].mean().sort_values(ascending=False).index
    return table.assign(group=[chr(65 + list(order).index(g)) for g in labels])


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
