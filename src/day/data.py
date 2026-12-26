"""Intraday data for the DAY engine.

Free data (yfinance) only gives ~60 days of 5-minute bars for equities/ETFs
- nowhere near the 3 months / 200+ trades your approval gate asks for. This
is a backtest on whatever's available, built to be swapped for a real
intraday data vendor or broker feed later without changing the strategy
code above it.
"""
import pandas as pd
import yfinance as yf
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "day"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DAY_UNIVERSE = ["SPY"]   # start with one liquid name; add more once this proves out
INTERVAL = "5m"
PERIOD = "60d"


def download_intraday(ticker, interval=INTERVAL, period=PERIOD):
    path = DATA_DIR / f"{ticker}_{interval}.csv"
    raw = yf.download(ticker, interval=interval, period=period,
                       auto_adjust=True, progress=False)
    raw.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in raw.columns]
    raw = raw.dropna(how="all")
    raw.to_csv(path)
    return raw


def load_intraday(ticker, interval=INTERVAL, period=PERIOD):
    path = DATA_DIR / f"{ticker}_{interval}.csv"
    if not path.exists():
        return download_intraday(ticker, interval, period)
    df = pd.read_csv(path, index_col=0)
    # bars span a DST change, so the raw CSV mixes UTC offsets; normalize to
    # UTC first, then back to US market time so session boundaries are right.
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df


if __name__ == "__main__":
    for t in DAY_UNIVERSE:
        bars = download_intraday(t)
        n_days = len(pd.Series(bars.index.date).unique())
        print(f"{t}: {len(bars)} bars across {n_days} sessions, "
              f"{bars.index.min()} to {bars.index.max()}")
