# Forecasting electric car sales in Sweden

**Question:** if goods take 3 months to arrive, which forecasting method should decide how many to order today?

I compared five methods, from "same as last year" to machine learning (LightGBM), on official monthly registrations of new electric cars for Sweden and its 21 counties, January 2015 to November 2026.

![Actual and forecast](results/actual_vs_forecast.png)

## Result

**Machine learning did not win.** Two classic methods, ETS and ARIMA, had the lowest error. ETS was chosen, because it was best on the earlier check months.

| Method | Error, whole country | Bias, whole country | Error, counties |
|---|---|---|---|
| ARIMA | 14.7% | +7.2% | 17.9% |
| **ETS (chosen)** | **14.8%** | **+3.9%** | **17.9%** |
| Same month last year | 15.9% | -11.9% | 18.7% |
| Last year x growth | 17.1% | -13.0% | 19.5% |
| LightGBM | 17.3% | -6.0% | 19.3% |

*Test months: October 2024 to November 2026. Error is the total miss divided by total actual sales. Positive bias means the forecast was too high.*

- **The gain is small overall and depends on how far ahead you look.** One month ahead, ETS is no better than "same month last year" (14.8% and 14.7%). Three months ahead, which is what the order needs, it is clearly better (13.0% and 17.1%).
- **It does not win every time.** Over all three months together, ETS beat "same month last year" in only 8 of the 24 test rounds. Its total miss was smaller, but it did not win more often.
- **Why LightGBM may have lost:** there are only 143 months of data, and the market changed suddenly when Sweden [ended its electric car bonus in November 2022](https://www.electrive.com/2022/11/08/sweden-drops-ev-subsidies-with-immediate-effect/). This is a possible explanation, not something the test proves.

## What it means for orders and stock

I simulated an imaginary importer with 5% of the market (about 480 cars a month) that orders every month and waits 3 months.

| Method | Extra buffer needed to serve 98% on time | Average stock at that level |
|---|---|---|
| Last year x growth | 312 cars | 174 cars |
| ARIMA | 82 cars | 195 cars |
| Same month last year | 312 cars | 211 cars |
| ETS | 150 cars | 221 cars |
| LightGBM | 310 cars | 274 cars |

- ETS needs about half the buffer of "same month last year", but ends up with about the same stock, because its forecasts run slightly high. **A lower forecast error did not automatically mean less stock.**
- If the buffer is set from the 2022 to 2024 errors, every method serves 100% on time but holds far more stock (346 to 555 cars). Those years were unusually hard to forecast, so the buffer should be reviewed often.

The buffer in the table is calculated looking back, so it compares the methods. It is not a buffer you could have known in advance.

## How the test works

1. Stand at the end of a past month and hide everything after it.
2. Forecast the next 3 months with every method.
3. Move one month forward and repeat, 48 rounds in total.
4. The first 24 rounds choose the method and the LightGBM settings. The last 24 rounds only measure the result.

## Next three months

ETS forecast for Sweden: December 2026 **18,400**, January 2027 **8,800**, February 2027 **10,000**.

Treat December with care. ETS was too high in both December months of the test (by 28% and 23% one month ahead), and the simple methods say 10,300 to 13,000.

## Limits

- Registrations are not the same as orders or customer demand.
- The models see only past registrations, not prices, subsidies, campaigns or new car models.
- The data is as published today. Any later corrections by the source would not have been known at the time.
- County forecasts are made separately, so they do not add up exactly to the Sweden forecast.
- ETS and ARIMA are too close to call one better than the other.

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
| `forecasting.py` | The five methods, the test and the stock simulation |
| `tune.py` | Tries LightGBM settings on the check months only |

## Data and credits

Data: Transport Analysis (Trafikanalys), published by Statistics Sweden, table [New registered passenger cars by region and fuel](https://www.statistikdatabasen.scb.se/pxweb/en/ssd/START__TK__TK1001__TK1001A/PersBilarDrivMedel/), downloaded 24 December 2026. Statistics Sweden states a [CC0 licence](https://www.scb.se/oppnadata/) for its open data and asks that statistics from other authorities name that authority. All forecasts and calculations are this project's own.

This is an independent learning project on public data. It was built with help from an AI assistant (Claude).
