"""Try a few settings per machine learning model on the check period only, never the test months.

python tune.py    The best line per model is copied by hand into SETTINGS in forecasting.py.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import forecasting as fc
import run

DATA = fc.load(Path(__file__).parent / "data" / "electric_car_registrations.csv")
GRID = {
    "SVM": [{"C": c, "epsilon": e} for c in (0.01, 0.03, 0.1, 1.0) for e in (0.1, 0.2)],
    "KNN": [{"n_neighbors": k} for k in (10, 20, 40, 80, 120, 160)],
    "Decision tree": [{"max_depth": d, "min_samples_leaf": n} for d in (3, 5, 8) for n in (10, 20, 40)],
}


def error(job):
    name, settings = job
    check, _ = run.periods(DATA)
    miss = total = 0
    for origin in check:
        f = fc.MODELS[name](DATA.loc[:origin], **settings)
        actual = DATA["Sweden"].loc[origin + 1 : origin + fc.LEAD_TIME].to_numpy()
        miss += abs(f[:, DATA.columns.get_loc("Sweden")] - actual).sum()
        total += actual.sum()
    return 100 * miss / total


if __name__ == "__main__":
    jobs = [(name, settings) for name, options in GRID.items() for settings in options]
    with ProcessPoolExecutor() as pool:
        results = sorted(zip(pool.map(error, jobs), jobs), key=lambda r: (r[1][0], r[0]))
    for pct, (name, settings) in results:
        print(f"{name:15} {pct:5.1f}%  {settings}")
