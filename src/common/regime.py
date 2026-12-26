"""Simple market-condition detection: trending, sideways, or volatile.

Deliberately simple rules, not a model - per your spec, anything fancier
(XGBoost etc.) only earns a place if it beats rules this simple.
"""
import numpy as np
import pandas as pd

TREND_SMA = 50
VOL_LOOKBACK = 20
VOL_PERCENTILE_WINDOW = 252
VOL_HIGH_PERCENTILE = 0.80
TREND_STRENGTH_THRESHOLD = 0.03   # |close/SMA50 - 1| above this counts as trending


def classify_regime(prices: pd.Series) -> pd.Series:
    """Per-asset daily regime label: 'trending', 'sideways', or 'volatile'.

    - volatile: realized vol is in the top 20% of its own trailing 1-year range.
    - trending: not volatile, and price is >3% away from its 50-day average.
    - sideways: everything else (close to its own recent average, calm).
    """
    daily_ret = prices.pct_change()
    vol = daily_ret.rolling(VOL_LOOKBACK).std() * np.sqrt(252)
    vol_pctile = vol.rolling(VOL_PERCENTILE_WINDOW).rank(pct=True)

    sma = prices.rolling(TREND_SMA).mean()
    trend_strength = (prices / sma - 1.0).abs()

    is_volatile = vol_pctile >= VOL_HIGH_PERCENTILE
    is_trending = (~is_volatile) & (trend_strength >= TREND_STRENGTH_THRESHOLD)

    regime = pd.Series("sideways", index=prices.index)
    regime[is_trending] = "trending"
    regime[is_volatile] = "volatile"
    regime[sma.isna()] = np.nan
    return regime


def classify_regime_panel(prices: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({t: classify_regime(prices[t]) for t in prices.columns})


def intraday_regime(bars: pd.DataFrame, lookback_bars: int = 12) -> pd.Series:
    """Same idea, for a single day's intraday bar series (close column)."""
    close = bars["close"]
    ret = close.pct_change()
    vol = ret.rolling(lookback_bars).std()
    vol_pctile = vol.rank(pct=True)
    sma = close.rolling(lookback_bars).mean()
    trend_strength = (close / sma - 1.0).abs()

    is_volatile = vol_pctile >= VOL_HIGH_PERCENTILE
    is_trending = (~is_volatile) & (trend_strength >= TREND_STRENGTH_THRESHOLD / 3)
    regime = pd.Series("sideways", index=bars.index)
    regime[is_trending] = "trending"
    regime[is_volatile] = "volatile"
    return regime
