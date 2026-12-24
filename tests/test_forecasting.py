import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import forecasting as fc


@pytest.fixture
def data():
    """Made-up numbers, only for checking the code."""
    months = pd.period_range("2015-01", periods=96, freq="M")
    t = np.arange(96)
    rng = np.random.default_rng(0)
    cols = {
        name: size * (1 + t / 60) * (1 + 0.2 * np.sin(2 * np.pi * t / 12)) * rng.lognormal(0, 0.05, 96)
        for name, size in {"Sweden": 5000, "A": 900, "B": 40}.items()
    }
    return pd.DataFrame(cols, index=months).round()


@pytest.mark.parametrize("name", list(fc.MODELS))
def test_models_never_see_the_future(data, name):
    origin = data.index[80]
    changed = data.copy()
    changed.loc[origin + 1:] = 999_999
    a = fc.backtest(data, [origin]).query("model == @name")["forecast"].to_numpy()
    b = fc.backtest(changed, [origin]).query("model == @name")["forecast"].to_numpy()
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("name", list(fc.MODELS))
def test_models_are_sensible_on_an_easy_series(data, name):
    f = fc.forecast(name, data.iloc[:-3])
    assert list(f.index) == list(data.index[-3:])
    assert (abs(f["Sweden"] / data["Sweden"].iloc[-3:] - 1) < 0.35).all()


def test_same_month_last_year(data):
    f = fc.forecast("Same month last year", data)
    assert f["A"].iloc[0] == data["A"].loc[f.index[0] - 12]


def test_score():
    r = pd.DataFrame({"model": "m", "forecast": [12.0, 6.0], "actual": [10.0, 10.0]})
    s = fc.score(r).loc["m"]
    assert s["error_pct"] == pytest.approx(30)
    assert s["bias_pct"] == pytest.approx(-10)


def _results(forecast, actual, n=10):
    first = pd.Period("2020-01", "M")
    return pd.DataFrame([
        dict(origin=first + i, month=first + i + s, step=s, forecast=forecast, actual=actual)
        for i in range(n) for s in (1, 2, 3)
    ])


def test_perfect_forecast_needs_no_stock():
    r = _results(100.0, 100.0)
    assert fc.planned_safety_stock(r, share=1) == pytest.approx(0)
    out, log = fc.simulate_stock(r, 0, share=1)
    assert out["served_on_time_pct"] == pytest.approx(100)
    assert out["avg_end_stock"] == pytest.approx(0)
    assert log["order"].tolist() == pytest.approx([100] * 10)


def test_low_forecast_needs_a_buffer():
    r = _results(80.0, 100.0)
    assert fc.simulate_stock(r, 0, share=1)[0]["served_on_time_pct"] < 100
    # 3 months x 20 cars too low = 60 extra cars needed
    assert fc.stock_needed(r, share=1, goal_pct=100)["safety_stock"] == pytest.approx(60, abs=0.01)


def test_check_and_test_months_do_not_overlap(data):
    import run

    check, test = run.periods(data)
    assert check[-1] + fc.LEAD_TIME < test[0] + 1


def test_county_groups(data):
    more = pd.concat([data, data[["A", "B"]].rename(columns={"A": "C", "B": "D"}) * 1.1], axis=1)
    g = fc.county_groups(more, groups=2)
    assert "Sweden" not in g.index
    assert g["group"].to_dict() == {"A": "A", "C": "A", "B": "B", "D": "B"}
