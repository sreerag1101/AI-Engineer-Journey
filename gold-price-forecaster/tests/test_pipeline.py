import numpy as np
import pandas as pd
import pytest

from src.features import clean_prices, build_features, make_target, prepare
from src.train import run, MODEL, NAIVE


def test_features_do_not_use_the_future(prices):
    """Row t of the features must be identical if we delete everything after t."""
    p = clean_prices(prices)
    full = build_features(p)
    t = p.index[800]
    truncated = build_features(p.loc[:t])
    pd.testing.assert_series_equal(full.loc[t], truncated.loc[t], check_names=False)


def test_target_is_next_day_return(prices):
    p = clean_prices(prices)
    y = make_target(p)
    t = p.index[500]
    nxt = p.index[501]
    expected = np.log(p.loc[nxt, "gold"] / p.loc[t, "gold"])
    assert y.loc[t] == pytest.approx(expected)
    assert np.isnan(y.iloc[-1])


def test_negative_oil_price_does_not_crash(prices):
    bad = prices.copy()
    bad.iloc[1000, bad.columns.get_loc("oil")] = -37.0
    X, y, gold = prepare(bad)
    assert np.isfinite(X.to_numpy()).all()


def test_missing_column_gives_clear_error(prices):
    with pytest.raises(ValueError, match="Missing columns"):
        clean_prices(prices.drop(columns=["silver"]))


def test_train_test_split_is_chronological_and_metrics_exist(prices):
    res = run(prices)
    assert res.n_train > res.n_test > 100
    assert res.test_frame.index.is_monotonic_increasing
    assert {NAIVE, MODEL} <= set(res.metrics)
    for m in res.metrics.values():
        assert m["MAE ($)"] > 0


def test_forecast_is_sane(prices):
    res = run(prices)
    point, low, high = res.forecast()
    assert low < point < high
    assert abs(point / res.latest_price - 1) < 0.2
