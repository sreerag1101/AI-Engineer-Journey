"""Single place for all settings, so nothing is hard-coded elsewhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "market.csv"
ARTIFACT_DIR = ROOT / "artifacts"

START = "2010-01-01"

# column name -> Yahoo Finance ticker
TICKERS = {
    "gold": "GC=F",       # gold futures (target)
    "silver": "SI=F",     # silver futures
    "oil": "CL=F",        # WTI crude oil futures
    "sp500": "^GSPC",     # S&P 500 index
    "usd": "DX-Y.NYB",    # US dollar index
    "us10y": "^TNX",      # US 10-year Treasury yield (in %)
}

TEST_FRAC = 0.2          # last 20% of the timeline is the untouched test set
N_CV_SPLITS = 5
