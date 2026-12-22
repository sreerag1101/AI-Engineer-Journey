"""Download daily closing prices from Yahoo Finance and save them as CSV.

Run from the project root:   python -m src.fetch_data
"""
import pandas as pd
import yfinance as yf

from src.config import RAW_PATH, START, TICKERS


def fetch(start: str = START) -> pd.DataFrame:
    raw = yf.download(
        list(TICKERS.values()),
        start=start,
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(
            "Yahoo Finance returned no data. Check your internet connection, "
            "wait a few minutes (rate limit) and try again."
        )

    close = raw["Close"].copy()
    close = close.rename(columns={ticker: name for name, ticker in TICKERS.items()})

    missing = [name for name in TICKERS if name not in close.columns]
    if missing:
        raise RuntimeError(f"No data came back for: {missing}")

    close = close[list(TICKERS)]
    close.index.name = "date"
    close = close.sort_index()
    close = close.dropna(how="all")

    thin = [c for c in close.columns if close[c].notna().sum() < 1000]
    if thin:
        raise RuntimeError(f"Too little history for: {thin}")
    return close


def main() -> None:
    df = fetch()
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH)
    print(f"Saved {len(df)} rows to {RAW_PATH}")
    print(f"Date range: {df.index.min().date()} -> {df.index.max().date()}")
    print(df.tail())
    print("\nMissing values per column:")
    print(df.isna().sum())


if __name__ == "__main__":
    main()
