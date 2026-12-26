"""Plain performance metrics for a NAV (equity curve) series."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def slice_nav(nav, start=None, end=None):
    s = nav.loc[start:end]
    return s / s.iloc[0]


def max_drawdown(nav):
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return dd.min()


def summarize(nav, rf=0.0):
    nav = nav.dropna()
    ret = nav.pct_change().dropna()
    n_years = len(nav) / TRADING_DAYS
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    ann_vol = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ret.mean() * TRADING_DAYS - rf) / ann_vol if ann_vol > 0 else np.nan
    mdd = max_drawdown(nav)
    calmar = cagr / abs(mdd) if mdd != 0 else np.nan
    total_return = nav.iloc[-1] / nav.iloc[0] - 1
    return {
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "years": n_years,
    }


def summary_table(navs: dict, start=None, end=None):
    rows = {}
    for name, nav in navs.items():
        sliced = slice_nav(nav, start, end)
        rows[name] = summarize(sliced)
    return pd.DataFrame(rows).T
