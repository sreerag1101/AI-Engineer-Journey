# 🥇 Gold Next-Day Forecaster

A small, honest forecasting project: predict tomorrow's gold price from market data
(silver, oil, S&P 500, US dollar index, 10-year Treasury yield) using regularised
linear regression, and compare it against simple baselines.

**Live app:** <PASTE YOUR STREAMLIT URL HERE>

## Why this project is built the way it is
- **No data leakage.** Features at day *t* use only information known at the close of day *t*. A unit test checks this.
- **Chronological split.** The last 20% of the timeline is the test set. No random shuffling, because shuffling a time series lets the model peek at the future.
- **Baselines first.** The model must beat "tomorrow = today" to count as useful.
- **Target = next-day log return**, which is more stable than raw prices. The forecast is converted back to dollars.

## Results (test set the model never saw)
| Model | MAE ($) | RMSE ($) | MAPE (%) | Direction accuracy (%) |
|---|---|---|---|---|
| Naive (tomorrow = today) | 34.083 | 54.267 | 0.967 | - |
| Mean-return baseline | 34.043 | 54.259 | 0.966 | 54.6 |
| Ridge regression | 34.192 | 54.150 | 0.971 | 50.9 |

Data: 4,274 rows, 2010-01-04 to 2026-12-22. Latest close $3,597.70, next-day forecast $3,600.96 (95% range $3,505.76-$3,698.75). Tests: 6 passed.

![Test forecast](artifacts/test_forecast.png)

The Ridge model did not beat the naive baseline on MAE/MAPE (34.19 vs 34.08), only slightly on RMSE, with 50.9% direction accuracy. This confirms daily gold is close to a random walk and same-day cross-market features add little next-day signal - an honest negative result, reported as-is.

## Run it locally
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.fetch_data           # downloads data to data/raw/market.csv
python -m src.train                # evaluates, writes artifacts/
python -m pytest -q                # 6 tests
streamlit run app.py
```

## Project structure
```
src/config.py       settings (tickers, split, paths)
src/fetch_data.py   download from Yahoo Finance
src/features.py     cleaning + leakage-safe features + target
src/train.py        time-series CV, baselines, evaluation, plots
app.py              Streamlit app
tests/              leakage, target, split and edge-case tests
```

## Limitations
- Daily gold prices are close to a random walk; small improvements over the naive baseline are expected.
- Gold futures (GC=F) are a continuous contract, so contract roll days can create small price jumps.
- Markets close at different times, so same-day cross-market features are approximate.
- Educational project. Not financial advice.

## Ideas to extend
Gradient boosting or a small neural net for comparison, a weekly forecast horizon, a scheduled GitHub Action to refresh the data, and an MLflow experiment log.
