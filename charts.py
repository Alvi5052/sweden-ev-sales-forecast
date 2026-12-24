"""Draw the charts in results/.   python charts.py   (after run.py)"""
from pathlib import Path

import matplotlib
import pandas as pd

import forecasting as fc

RESULTS = Path(__file__).parent / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(ax, title, subtitle):
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def actual_vs_forecast(data, results, name):
    """Test months: actual sales against the forecast made 3 months earlier."""
    import matplotlib.pyplot as plt

    r = results.query("model == @name and region == 'Sweden' and period == 'test' and step == 3")
    f = r.set_index("month")["forecast"].sort_index()
    a = data["Sweden"].loc[f.index[0] - 24 :]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(a.index.to_timestamp(), a, color=BLUE, lw=2, label="Actual")
    ax.plot(f.index.to_timestamp(), f, color=ORANGE, lw=2, label=f"Forecast made 3 months before ({name})")
    ax.axvline(f.index[0].to_timestamp(), color=MUTED, lw=1, ls=":")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(0, 1.25 * max(a.max(), f.max()))  # room for the legend
    ax.grid(axis="y", color=GRID)
    _style(ax, "New electric cars registered in Sweden per month",
           "The forecast only covers the test months, right of the dotted line")
    ax.legend(frameon=False, labelcolor=INK, loc="upper left", ncols=2)
    fig.tight_layout()
    return fig


def model_errors(scores):
    """Forecast error per model on the test months."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    order = list(fc.MODELS)[::-1]
    for ax, level in zip(axes, ("Sweden", "Counties")):
        s = scores.query("period == 'test' and level == @level").set_index("model").loc[order]
        ax.barh(s.index, s["error_pct"], color=BLUE, height=0.55)
        for i, v in enumerate(s["error_pct"]):
            ax.text(v, i, f" {v:.1f}%", va="center", color=INK, fontsize=9.5)
        ax.set_xlim(0, s["error_pct"].max() * 1.2)
        ax.set_xticks([])
        title = "Whole country" if level == "Sweden" else "21 counties"
        _style(ax, title, "Forecast error on the test months, lower is better")
        ax.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    return fig


def main():
    matplotlib.use("Agg")
    data = fc.load(RESULTS.parent / "data" / "electric_car_registrations.csv")
    results = pd.read_csv(RESULTS / "backtest.csv")
    results["month"] = pd.PeriodIndex(results["month"], freq="M")
    scores = pd.read_csv(RESULTS / "scores.csv")
    chosen = scores.query("period == 'check' and level == 'Sweden'").iloc[0]["model"]
    actual_vs_forecast(data, results, chosen).savefig(RESULTS / "actual_vs_forecast.png", dpi=150)
    model_errors(scores).savefig(RESULTS / "model_errors.png", dpi=150)


if __name__ == "__main__":
    main()
