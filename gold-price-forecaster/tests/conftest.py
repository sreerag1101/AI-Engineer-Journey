import numpy as np
import pandas as pd
import pytest


def make_prices(n=1500, seed=0):
    """Synthetic random-walk market data with the same columns as the real CSV."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n, name="date")
    def walk(start, vol):
        return start * np.exp(np.cumsum(rng.normal(0, vol, n)))
    df = pd.DataFrame({
        "gold": walk(1200, 0.009),
        "silver": walk(16, 0.016),
        "oil": walk(60, 0.02),
        "sp500": walk(2500, 0.01),
        "usd": walk(95, 0.004),
        "us10y": 2.0 + np.cumsum(rng.normal(0, 0.03, n)).clip(-1.5, 3),
    }, index=idx)
    return df


@pytest.fixture
def prices():
    return make_prices()
