"""Train, evaluate honestly, and (optionally) save results.

Run from the project root:   python -m src.train
"""
import argparse
import json
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACT_DIR, N_CV_SPLITS, RAW_PATH, TEST_FRAC
from src.features import prepare

NAIVE = "Naive (tomorrow = today)"
MEAN = "Mean-return baseline"
MODEL = "Ridge regression"


@dataclass
class Result:
    model: Pipeline
    metrics: dict
    best_alpha: float
    resid_std: float          # std of holdout errors, in log-return space
    test_frame: pd.DataFrame  # actual vs predicted prices on the test set
    coefs: pd.Series          # standardised coefficients
    latest_date: pd.Timestamp
    latest_price: float
    latest_features: pd.DataFrame
    n_train: int
    n_test: int

    def forecast(self):
        """Next-day price with an approximate 95% range."""
        ret = float(self.model.predict(self.latest_features)[0])
        point = self.latest_price * np.exp(ret)
        low = self.latest_price * np.exp(ret - 1.96 * self.resid_std)
        high = self.latest_price * np.exp(ret + 1.96 * self.resid_std)
        return point, low, high


def price_metrics(actual, pred, prev, directional=True):
    actual, pred, prev = map(np.asarray, (actual, pred, prev))
    return {
        "MAE ($)": float(mean_absolute_error(actual, pred)),
        "RMSE ($)": float(np.sqrt(mean_squared_error(actual, pred))),
        "MAPE (%)": float(np.mean(np.abs(actual - pred) / actual) * 100),
        "Direction accuracy (%)": (
            float(np.mean(np.sign(pred - prev) == np.sign(actual - prev)) * 100)
            if directional else None
        ),
    }


def run(prices: pd.DataFrame, test_frac: float = TEST_FRAC) -> Result:
    X, y, gold = prepare(prices)
    latest_features = X.iloc[[-1]]
    latest_date, latest_price = X.index[-1], float(gold.iloc[-1])

    labelled = y.notna()
    X_l, y_l, gold_l = X[labelled], y[labelled], gold[labelled]

    # chronological split: the test set is strictly AFTER the training set
    cut = int(len(X_l) * (1 - test_frac))
    X_tr, X_te = X_l.iloc[:cut], X_l.iloc[cut:]
    y_tr, y_te = y_l.iloc[:cut], y_l.iloc[cut:]
    gold_te = gold_l.iloc[cut:]
    assert X_tr.index.max() < X_te.index.min(), "train/test overlap!"

    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
    search = GridSearchCV(
        pipe,
        {"ridge__alpha": np.logspace(-2, 3, 12)},
        cv=TimeSeriesSplit(n_splits=N_CV_SPLITS),
        scoring="neg_mean_absolute_error",
    )
    search.fit(X_tr, y_tr)
    pred_te = search.predict(X_te)

    actual_next = gold_te.to_numpy() * np.exp(y_te.to_numpy())
    preds = {
        NAIVE: gold_te.to_numpy(),
        MEAN: gold_te.to_numpy() * np.exp(float(y_tr.mean())),
        MODEL: gold_te.to_numpy() * np.exp(pred_te),
    }
    metrics = {
        name: price_metrics(actual_next, p, gold_te.to_numpy(), directional=(name != NAIVE))
        for name, p in preds.items()
    }

    resid_std = float(np.std(y_te.to_numpy() - pred_te))
    final = clone(search.best_estimator_).fit(X_l, y_l)   # refit on all labelled data
    coefs = pd.Series(final.named_steps["ridge"].coef_, index=X_l.columns).sort_values()

    test_frame = pd.DataFrame(
        {"actual": actual_next, "naive": preds[NAIVE], "model": preds[MODEL]},
        index=X_te.index,
    )
    return Result(
        model=final,
        metrics=metrics,
        best_alpha=float(search.best_params_["ridge__alpha"]),
        resid_std=resid_std,
        test_frame=test_frame,
        coefs=coefs,
        latest_date=latest_date,
        latest_price=latest_price,
        latest_features=latest_features,
        n_train=len(X_tr),
        n_test=len(X_te),
    )


def plot_test(result: Result, path) -> None:
    tf = result.test_frame.tail(250)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(tf.index, tf["actual"], label="Actual", lw=1.8)
    ax[0].plot(tf.index, tf["model"], label="Ridge", lw=1.2)
    ax[0].plot(tf.index, tf["naive"], label="Naive", lw=1, alpha=0.7)
    ax[0].set_title("Next-day gold price on the test set (last 250 days)")
    ax[0].legend()
    ax[0].tick_params(axis="x", rotation=30)
    maes = {k: v["MAE ($)"] for k, v in result.metrics.items()}
    ax[1].bar(range(len(maes)), list(maes.values()), color=["#999", "#bbb", "#d4a017"])
    ax[1].set_xticks(range(len(maes)))
    ax[1].set_xticklabels(["Naive", "Mean-return", "Ridge"])
    ax[1].set_title("Test MAE in dollars (lower is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_prices(path=RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(RAW_PATH))
    parser.add_argument("--out", default=str(ARTIFACT_DIR))
    args = parser.parse_args()

    result = run(load_prices(args.data))

    out = type(ARTIFACT_DIR)(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "latest_date": str(result.latest_date.date()),
        "latest_gold_price": result.latest_price,
        "n_train": result.n_train,
        "n_test": result.n_test,
        "best_alpha": result.best_alpha,
        "metrics": result.metrics,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    plot_test(result, out / "test_forecast.png")

    print(pd.DataFrame(result.metrics).T.round(3).to_string())
    point, low, high = result.forecast()
    print(f"\nLatest close ({result.latest_date.date()}): ${result.latest_price:,.2f}")
    print(f"Next-day forecast: ${point:,.2f}  (95% range ${low:,.2f} - ${high:,.2f})")
    print(f"Saved: {out / 'metrics.json'} and {out / 'test_forecast.png'}")


if __name__ == "__main__":
    main()
