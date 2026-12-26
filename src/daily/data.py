"""Download and cache daily price data for the ETF universe."""
import pandas as pd
import yfinance as yf
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# 10 liquid, diverse ETFs: broad US equity, sectors, international, bonds, gold.
UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "XLE", "XLF", "XLK", "TLT", "GLD"]

CASH_YIELD_TICKER = "^IRX"  # 13-week T-bill discount yield, annualized %


def download_prices(tickers=UNIVERSE, start="1990-01-01", cache_file="prices.csv"):
    """Download daily adjusted close for all tickers and cache to CSV.

    auto_adjust=True makes the Close column dividend- and split-adjusted,
    i.e. it approximates total return.
    """
    path = DATA_DIR / cache_file
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    close = raw["Close"].dropna(how="all")
    close.to_csv(path)
    return close


def download_ohlc(tickers=UNIVERSE, start="1990-01-01"):
    """Download adjusted High/Low/Close for ATR, cached as separate CSVs."""
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    high = raw["High"].dropna(how="all")
    low = raw["Low"].dropna(how="all")
    close = raw["Close"].dropna(how="all")
    high.to_csv(DATA_DIR / "high.csv")
    low.to_csv(DATA_DIR / "low.csv")
    close.to_csv(DATA_DIR / "prices.csv")
    return high, low, close


def load_ohlc(tickers=UNIVERSE):
    hp, lp, cp = DATA_DIR / "high.csv", DATA_DIR / "low.csv", DATA_DIR / "prices.csv"
    if not (hp.exists() and lp.exists()):
        return download_ohlc(tickers)
    high = pd.read_csv(hp, index_col=0, parse_dates=True)
    low = pd.read_csv(lp, index_col=0, parse_dates=True)
    close = pd.read_csv(cp, index_col=0, parse_dates=True)
    return high, low, close


def load_prices(cache_file="prices.csv", tickers=UNIVERSE):
    path = DATA_DIR / cache_file
    if not path.exists():
        return download_prices(tickers, cache_file=cache_file)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


def load_cash_yield(start="1990-01-01"):
    """Daily 13-week T-bill annualized yield (%), forward-filled, for cash accrual."""
    path = DATA_DIR / "cash_yield.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    raw = yf.download(CASH_YIELD_TICKER, start=start, progress=False)
    yld = raw["Close"].iloc[:, 0] if hasattr(raw["Close"], "columns") else raw["Close"]
    yld = yld.ffill()
    yld.to_csv(path)
    return yld


def common_history(df):
    """Trim to the date range where every ticker has data (no gaps)."""
    first_valid = df.apply(lambda c: c.first_valid_index()).max()
    df = df.loc[first_valid:]
    df = df.dropna(how="any")
    return df


if __name__ == "__main__":
    high, low, close = download_ohlc()
    close_common = common_history(close)
    print(f"Tickers: {list(close_common.columns)}")
    print(f"Common date range: {close_common.index.min().date()} to {close_common.index.max().date()}")
    print(f"Rows: {len(close_common)}")
    close_common.to_csv(DATA_DIR / "prices_common.csv")

    cash_yield = load_cash_yield()
    print(f"Cash yield series: {cash_yield.index.min().date()} to {cash_yield.index.max().date()}, "
          f"last value {cash_yield.iloc[-1]:.2f}%")
