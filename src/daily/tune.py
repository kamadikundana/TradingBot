"""Tune the bot's parameters on the DEVELOPMENT period only.

The held-out last 2 years are never touched here - this script truncates
the price panel to the development window before running anything, so
there is no way for a parameter choice to "see" the holdout.
"""
import sys
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.daily.data import load_prices, common_history
from src.daily.strategies import compute_signals, simulate_momentum_bot
from src.daily.metrics import summarize

HOLDOUT_YEARS = 2

MOMENTUM_LOOKBACKS = [63, 126, 189, 252]
TREND_SMAS = [100, 150, 200]
TARGET_VOLS = [0.10, 0.15, 0.20]


def dev_only(prices):
    holdout_start = prices.index.max() - pd.DateOffset(years=HOLDOUT_YEARS)
    return prices.loc[prices.index < holdout_start]


def main():
    prices = common_history(load_prices())
    dev_prices = dev_only(prices)
    tickers = list(dev_prices.columns)

    results = []
    for mom_lb, trend_sma, target_vol in product(MOMENTUM_LOOKBACKS, TREND_SMAS, TARGET_VOLS):
        momentum, trend_ok, vol = compute_signals(
            dev_prices, momentum_lookback=mom_lb, trend_sma=trend_sma)
        nav, _ = simulate_momentum_bot(
            dev_prices, tickers, momentum, trend_ok, vol,
            target_vol=target_vol, halt_cooldown_days=63)
        m = summarize(nav / nav.iloc[0])
        results.append({
            "momentum_lookback": mom_lb, "trend_sma": trend_sma, "target_vol": target_vol,
            **m,
        })

    df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    out_dir = Path(__file__).resolve().parent.parent.parent / "reports" / "daily"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "tuning_grid_dev_only.csv", index=False)

    print(f"Swept {len(df)} parameter combinations on the DEVELOPMENT period only "
          f"({dev_prices.index.min().date()} to {dev_prices.index.max().date()}).")
    print()
    print("Top 10 by development-period Sharpe:")
    print(df.head(10).round(4).to_string(index=False))
    print()
    best = df.iloc[0]
    print(f"Best: momentum_lookback={int(best.momentum_lookback)}, "
          f"trend_sma={int(best.trend_sma)}, target_vol={best.target_vol} "
          f"-> dev Sharpe {best.sharpe:.2f}, CAGR {best.cagr:.1%}, "
          f"max_drawdown {best.max_drawdown:.1%}")


if __name__ == "__main__":
    main()
