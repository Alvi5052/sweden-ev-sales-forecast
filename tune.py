"""Try a few LightGBM settings on the check period only (never on the test months).

python tune.py    The best line is copied by hand into LIGHTGBM_SETTINGS.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

import forecasting as fc
import run

DATA = fc.load(Path(__file__).parent / "data" / "electric_car_registrations.csv")


def error(settings):
    check, _ = run.periods(DATA)
    miss = total = 0
    for origin in check:
        f = fc.lightgbm(DATA.loc[:origin], settings)
        actual = DATA["Sweden"].loc[origin + 1 : origin + fc.LEAD_TIME].to_numpy()
        miss += abs(f[:, DATA.columns.get_loc("Sweden")] - actual).sum()
        total += actual.sum()
    return 100 * miss / total


if __name__ == "__main__":
    grid = [
        {"n_estimators": n, "num_leaves": leaves, "min_child_samples": m}
        for n, leaves, m in product((100, 300), (7, 15), (30, 80))
    ]
    with ProcessPoolExecutor() as pool:
        table = pd.DataFrame(grid).assign(error_pct=list(pool.map(error, grid)))
    print(table.sort_values("error_pct").round(1).to_string(index=False))
