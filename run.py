"""Run the whole comparison and save tables to results/.   python run.py"""
from pathlib import Path

import pandas as pd

import forecasting as fc

HERE = Path(__file__).parent
CHECK_MONTHS = 24  # used to choose the model
TEST_MONTHS = 24   # used once, to report how good the choice was


def periods(data):
    """Forecast origins: the last month whose sales are known when the forecast is made."""
    test = pd.period_range(end=data.index[-1] - fc.LEAD_TIME, periods=TEST_MONTHS, freq="M")
    check = pd.period_range(end=test[0] - fc.LEAD_TIME, periods=CHECK_MONTHS, freq="M")
    return check, test  # the last check target is before the first test target


def main():
    data = fc.load(HERE / "data" / "electric_car_registrations.csv")
    check, test = periods(data)
    results = pd.concat([
        fc.backtest(data, check).assign(period="check"),
        fc.backtest(data, test).assign(period="test"),
    ])
    results.to_csv(HERE / "results" / "backtest.csv", index=False, float_format="%.2f")

    tables = []
    for period in ("check", "test"):
        for level in ("Sweden", "Counties"):
            r = results[(results["period"] == period) & ((results["region"] == "Sweden") == (level == "Sweden"))]
            tables.append(fc.score(r).reset_index().assign(period=period, level=level))
    scores = pd.concat(tables)
    scores.to_csv(HERE / "results" / "scores.csv", index=False, float_format="%.2f")

    national = results[results["region"] == "Sweden"]
    stock = {}
    for name in fc.MODELS:
        r = national[national["model"] == name]
        r_test = r[r["period"] == "test"]
        plan, _ = fc.simulate_stock(r_test, fc.planned_safety_stock(r[r["period"] == "check"]))
        needed = fc.stock_needed(r_test)
        stock[name] = {
            "planned_safety_stock": plan["safety_stock"],
            "planned_avg_stock": plan["avg_end_stock"],
            "planned_served_pct": plan["served_on_time_pct"],
            "needed_buffer_for_98pct": needed["safety_stock"],
            "avg_stock_at_98pct": needed["avg_end_stock"],
        }
    stock = pd.DataFrame(stock).T.rename_axis("model")
    stock.to_csv(HERE / "results" / "stock.csv", float_format="%.1f")

    groups = fc.county_groups(data)
    test_rows = results[(results["period"] == "test") & (results["model"] == "ETS")]
    groups["ets_error_pct"] = [
        fc.score(test_rows[test_rows["region"] == c])["error_pct"].iloc[0] for c in groups.index
    ]
    groups.sort_values(["group", "cars_per_month"], ascending=[True, False]).to_csv(
        HERE / "results" / "county_groups.csv", float_format="%.1f")

    chosen = scores[(scores["period"] == "check") & (scores["level"] == "Sweden")].iloc[0]["model"]
    future = fc.forecast(chosen, data)
    future.round(0).astype(int).rename_axis("month").to_csv(HERE / "results" / "next_3_months.csv")

    print(scores.round(1).to_string(index=False))
    print("\nChosen on the check period:", chosen)
    print(stock.round(1).to_string())
    print(future["Sweden"].round(0).to_string())


if __name__ == "__main__":
    main()
