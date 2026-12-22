"""Feature engineering.

Golden rule (no data leakage): a feature in row t may only use information
that is known at the close of day t. The target in row t is what happens on
day t+1.
"""
import numpy as np
import pandas as pd

PRICE_COLS = ["gold", "silver", "oil", "sp500", "usd", "us10y"]
RET_CLIP = 0.25     # clip absurd daily log returns (e.g. oil in April 2020)
YIELD_CLIP = 1.0    # clip daily yield change, in percentage points


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PRICE_COLS if c not in prices.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    p = prices[PRICE_COLS].sort_index().astype(float)
    # zero/negative prices (WTI oil, 20 April 2020) break log(); treat as missing
    p = p.where(p > 0)
    # markets have different holidays: carry the last value forward (max 3 days)
    p = p.ffill(limit=3).dropna()
    if len(p) < 300:
        raise ValueError(f"Only {len(p)} usable rows after cleaning; need at least 300.")
    return p


def build_features(p: pd.DataFrame) -> pd.DataFrame:
    logp = np.log(p[["gold", "silver", "oil", "sp500", "usd"]])
    r = logp.diff()
    g = r["gold"]

    f = pd.DataFrame(index=p.index)
    for lag in (0, 1, 2, 4):
        f[f"gold_ret_lag{lag}"] = g.shift(lag)
    f["gold_ret_mean5"] = g.rolling(5).mean()
    f["gold_ret_mean20"] = g.rolling(20).mean()
    f["gold_vol20"] = g.rolling(20).std()
    for c in ("silver", "oil", "sp500", "usd"):
        f[f"{c}_ret"] = r[c]
    f = f.clip(-RET_CLIP, RET_CLIP)
    f["us10y_chg"] = p["us10y"].diff().clip(-YIELD_CLIP, YIELD_CLIP)
    return f


def make_target(p: pd.DataFrame) -> pd.Series:
    """Next-day gold log return. The last row has no tomorrow, so it is NaN."""
    lg = np.log(p["gold"])
    return (lg.shift(-1) - lg).rename("target")


def prepare(prices: pd.DataFrame):
    """Return (X, y, gold_price). X keeps the last row (used for the live forecast);
    y is NaN on that row."""
    p = clean_prices(prices)
    X = build_features(p).dropna()
    y = make_target(p).reindex(X.index)
    gold = p["gold"].reindex(X.index)
    return X, y, gold
