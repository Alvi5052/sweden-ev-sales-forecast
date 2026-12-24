"""Build and run notebook.ipynb.   python make_notebook.py   (after run.py)"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Which model forecasts electric car sales best?\n\n"
       "Monthly new electric car registrations in Sweden and its 21 counties. An importer who waits "
       "3 months for goods must order today for sales 3 months ahead, so every model forecasts 1 to 3 months ahead."),
    code("import pandas as pd\nimport forecasting as fc\nimport charts\n\n"
         "data = fc.load('data/electric_car_registrations.csv')\n"
         "print(data.index.min(), 'to', data.index.max(), '|', data.shape[1], 'series')\n"
         "data['Sweden'].groupby(data.index.year).sum().rename('electric cars per year')"),
    md("## The eight models\n\n"
       "1. **Same month last year**: next December = last December.\n"
       "2. **Last year x growth**: the same, multiplied by the past year's growth.\n"
       "3. **ETS**: follows level, trend and season, trusting recent months more.\n"
       "4. **ARIMA**: learns from how this month differs from last month and last year.\n"
       "5. **Linear regression**: a weighted sum of clues, such as last month and same month last year.\n"
       "6. **SVM**: a smooth curve through the same clues that ignores small misses.\n"
       "7. **KNN**: finds the most similar past situations and takes their average.\n"
       "8. **Decision tree**: a chain of yes/no questions about the clues.\n\n"
       "Models 5 to 8 are machine learning. They get the same clues and learn from all regions together.\n\n"
       "Example: what each model says for the next three months."),
    code("pd.DataFrame({m: fc.forecast(m, data)['Sweden'] for m in fc.MODELS}).round(0).astype(int)"),
    md("## Fair test\n\n"
       "For each past month, a model only sees data up to that month and forecasts the next three. "
       "The first 24 rounds (**check**) choose the model. The last 24 rounds (**test**) show how good that choice was. "
       "`run.py` does this in about a minute; here we read its saved results.\n\n"
       "- **error_pct**: total miss as % of actual sales. Lower is better.\n"
       "- **bias_pct**: above 0 means forecasts were too high overall, below 0 too low."),
    code("scores = pd.read_csv('results/scores.csv')\n"
         "scores.pivot(index='model', columns=['level', 'period'], values=['error_pct', 'bias_pct']).round(1)"),
    code("charts.model_errors(scores);"),
    code("results = pd.read_csv('results/backtest.csv')\n"
         "results['month'] = pd.PeriodIndex(results['month'], freq='M')\n"
         "charts.actual_vs_forecast(data, results, 'ETS');"),
    md("## Where the difference comes from\n\nError % for the whole country in the test months, by how far ahead the forecast looks."),
    code("s = results.query(\"region == 'Sweden' and period == 'test'\")\n"
         "s = s.assign(miss=(s['forecast'] - s['actual']).abs())\n"
         "g = s.groupby(['model', 'step'])[['miss', 'actual']].sum()\n"
         "(100 * g['miss'] / g['actual']).unstack().round(1).rename(columns=lambda k: f'{k} month(s) ahead')"),
    md("## What it means for import orders\n\n"
       "An imaginary importer with 5% of the market orders every month and waits 3 months. "
       "`needed_buffer_for_98pct` is, looking back, the extra stock needed to serve 98% of customers on time."),
    code("pd.read_csv('results/stock.csv', index_col='model').round(0)"),
    md("## Which counties behave alike? (K-means)\n\n"
       "K-means does not forecast. It groups counties by size, growth and how jumpy sales are. "
       "Large, steady counties are easier to forecast, so they need less extra stock for their size."),
    code("groups = pd.read_csv('results/county_groups.csv', index_col='region')\n"
         "groups.groupby('group').agg(counties=('growth_pct', 'size'), cars_per_month=('cars_per_month', 'mean'),\n"
         "    growth_pct=('growth_pct', 'mean'), jumpiness_pct=('jumpiness_pct', 'mean'), ets_error_pct=('ets_error_pct', 'mean')).round(1)"),
    code("groups"),
    md("## Conclusion\n\nSee the README for the reading of these numbers and their limits."),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=300).preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "notebook.ipynb")
print("notebook.ipynb written")
