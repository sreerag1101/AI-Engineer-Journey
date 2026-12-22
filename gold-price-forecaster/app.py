"""Streamlit app. Run locally:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.config import RAW_PATH
from src.train import MODEL, NAIVE, load_prices, run

st.set_page_config(page_title="Gold Next-Day Forecaster", page_icon="🥇", layout="centered")


@st.cache_data
def get_prices() -> pd.DataFrame:
    return load_prices(RAW_PATH)


@st.cache_resource
def get_result():
    # Training takes a second, so we train at start-up instead of loading a pickle.
    # This avoids scikit-learn version mismatches between laptop and cloud.
    return run(get_prices())


st.title("🥇 Gold Next-Day Forecaster")
st.caption("A regularised linear model on market data. Educational project, not financial advice.")

if not RAW_PATH.exists():
    st.error("Data file not found. Run `python -m src.fetch_data` first.")
    st.stop()

prices = get_prices()
res = get_result()
point, low, high = res.forecast()

c1, c2 = st.columns(2)
c1.metric(f"Last close ({res.latest_date.date()})", f"${res.latest_price:,.2f}")
c2.metric("Next-day forecast", f"${point:,.2f}", f"{point - res.latest_price:+,.2f}")
st.write(f"Approximate 95% range: **${low:,.2f} to ${high:,.2f}**")

st.subheader("How good is it? (test set the model never saw)")
table = pd.DataFrame(res.metrics).T
shown = table.apply(lambda col: col.map(lambda v: "-" if pd.isna(v) else f"{v:,.2f}"))
st.dataframe(shown)
naive_mae, model_mae = res.metrics[NAIVE]["MAE ($)"], res.metrics[MODEL]["MAE ($)"]
change = (naive_mae - model_mae) / naive_mae * 100
st.info(
    f"Compared with the naive guess 'tomorrow = today', the model's average error is "
    f"{abs(change):.1f}% {'lower' if change > 0 else 'higher'}. "
    "Daily gold prices are very hard to predict, so a small gap is normal."
)

st.subheader("Gold price, last 120 days")
st.line_chart(prices["gold"].dropna().tail(120))

st.subheader("What drives the forecast?")
st.caption("Standardised coefficients: bigger bars mean a bigger influence on tomorrow's return.")
st.bar_chart(res.coefs)

st.caption(f"Trained on {res.n_train} days, tested on {res.n_test} days. Data: Yahoo Finance.")
