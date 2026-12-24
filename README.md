# Forecasting electric car sales in Sweden

**Question:** if goods take 3 months to arrive, which forecasting method should decide how many to order today?

I compared eight methods on official monthly registrations of new electric cars for Sweden and its 21 counties, January 2015 to November 2026: two simple rules, two classic forecasting methods (ETS, ARIMA) and four machine learning methods (linear regression, SVM, KNN, decision tree).

![Forecast error per method](results/model_errors.png)

## Result

**No method was best in both periods.** ETS was best on the check months, so it was the one chosen. On the later test months, SVM had the lowest error.

| Method | Error, check months | Error, test months | Bias, test months |
|---|---|---|---|
| SVM | 31.6% | **13.0%** | -2.5% |
| ARIMA | 26.0% | 14.7% | +7.2% |
| **ETS (chosen)** | **25.1%** | 14.8% | +3.9% |
| Linear regression | 29.8% | 15.2% | +3.7% |
| KNN | 27.1% | 15.4% | +3.7% |
| Same month last year | 31.2% | 15.9% | -11.9% |
| Last year x growth | 32.2% | 17.1% | -13.0% |
| Decision tree | 31.5% | 19.4% | +3.1% |

*Whole country. Check months: August 2022 to September 2024. Test months: October 2024 to November 2026. Error is the total miss divided by total actual sales. Positive bias means the forecast was too high.*

- **Why I do not simply switch to SVM:** picking the winner after seeing the test months would make the test unfair. SVM was among the weakest in the check months, when Sweden [ended its electric car bonus](https://www.electrive.com/2022/11/08/sweden-drops-ev-subsidies-with-immediate-effect/) and the market jumped. It is the one to watch on new months.
- **How far ahead matters.** One month ahead, SVM is best (11.6%, ETS 14.8%). Three months ahead, which is what the order needs, ETS is best (13.0%, SVM 14.5%).
- **The simple rule is hard to beat.** Over all three months together, SVM beat "same month last year" in 14 of the 24 test rounds, and ETS in only 8. Their gain is that their total miss is smaller.

![Actual and forecast](results/actual_vs_forecast.png)

## What it means for orders and stock

I simulated an imaginary importer with 5% of the market (about 480 cars a month) that orders every month and waits 3 months.

| Method | Extra buffer needed to serve 98% on time | Average stock at that level |
|---|---|---|
| Last year x growth | 312 cars | 174 cars |
| ARIMA | 82 cars | 195 cars |
| Same month last year | 312 cars | 211 cars |
| SVM | 220 cars | 217 cars |
| ETS | 150 cars | 221 cars |
| Decision tree | 156 cars | 237 cars |
| KNN | 192 cars | 262 cars |
| Linear regression | 201 cars | 271 cars |

- **A lower forecast error did not automatically mean less stock.** SVM and ETS need a smaller buffer than "same month last year", but end up with about the same stock, because their forecasts are higher to begin with.
- If the buffer is set from the errors of the check months, every method serves 100% on time but holds far more stock (346 to 598 cars). Those months were unusually hard to forecast, so the buffer should be reviewed often.

The buffer in the table is calculated looking back, so it compares the methods. It is not a buffer you could have known in advance.

## Which counties behave alike

K-means does not forecast. I used it to group the counties by size, growth and how jumpy their sales are.

| Group | Counties | Cars per month, average | Growth, last 12 months | ETS error, test months |
|---|---|---|---|---|
| A: large and steadier | 3 | 2,433 | 25% | 15.3% |
| B: smaller | 14 | 194 | 46% | 20.8% |
| C: smaller, fast-growing and jumpy | 4 | 149 | 74% | 23.6% |

Stockholm, Västra Götaland and Skåne are easier to forecast. The jumpy counties need more extra stock for their size.

## How the test works

1. Stand at the end of a past month and hide everything after it.
2. Forecast the next 3 months with every method.
3. Move one month forward and repeat, 48 rounds in total.
4. The first 24 rounds choose the method and the settings of SVM, KNN and the decision tree. The last 24 rounds only measure the result.

## Next three months

ETS forecast for Sweden: December 2026 **18,400**, January 2027 **8,800**, February 2027 **10,000**.

Treat December with care. ETS was too high in both December months of the test (by 28% and 23% one month ahead), SVM says 15,900, and the simple rules say 10,300 to 13,000.

## Limits

- Registrations are not the same as orders or customer demand.
- The models see only past registrations, not prices, subsidies, campaigns or new car models.
- The data is as published today. Any later corrections by the source would not have been known at the time.
- County forecasts are made separately, so they do not add up exactly to the Sweden forecast.
- 24 test rounds are few. Most of the methods are too close to rank with confidence.
- The best KNN setting may be partly luck: nearby settings gave clearly higher errors on the check months.
- A first version also tested LightGBM (17.3% error on the test months). It was replaced by simpler methods.

## Run it

```
pip install -r requirements.txt
python get_data.py        # download the data (already included)
python run.py             # compare the methods, about 1 minute
python charts.py          # draw the charts
python make_notebook.py   # rebuild notebook.ipynb
python -m pytest          # checks, including that no model sees the future
```

| File | What it does |
|---|---|
| `notebook.ipynb` | The project step by step, with results |
| `forecasting.py` | The eight methods, the test, the county groups and the stock simulation |
| `tune.py` | Tries SVM, KNN and decision tree settings on the check months only |

## Data and credits

Data: Transport Analysis (Trafikanalys), published by Statistics Sweden, table [New registered passenger cars by region and fuel](https://www.statistikdatabasen.scb.se/pxweb/en/ssd/START__TK__TK1001__TK1001A/PersBilarDrivMedel/), downloaded 24 December 2026. Statistics Sweden states a [CC0 licence](https://www.scb.se/oppnadata/) for its open data and asks that statistics from other authorities name that authority. All forecasts and calculations are this project's own.

This is an independent learning project on public data. It was built with help from an AI assistant (Claude).
