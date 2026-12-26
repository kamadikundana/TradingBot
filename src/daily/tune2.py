"""Second tuning pass, dev-only: rebalance frequency and skip-month momentum.

Builds on the round-1 winner (189-day momentum, 200-day trend filter, 10%
vol target) and only varies the two new dimensions, again never touching
the 2-year holdout.
"""
import sys
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.daily.data import load_prices, common_history
from src.daily.strategies import compute_signals, simulate_momentum_bot
from src.daily.metrics import summarize
from src.daily.tune import dev_only

TREND_SMA = 200
TARGET_VOL = 0.10

MOMENTUM_LOOKBACKS = [126, 189, 252]
SKIP_DAYS = [0, 21]
REBAL_FREQS = ["MS", "W-MON"]


def main():
    prices = common_history(load_prices())
    dev_prices = dev_only(prices)
    tickers = list(dev_prices.columns)

    results = []
    for mom_lb, skip, freq in product(MOMENTUM_LOOKBACKS, SKIP_DAYS, REBAL_FREQS):
        momentum, trend_ok, vol = compute_signals(
            dev_prices, momentum_lookback=mom_lb, trend_sma=TREND_SMA,
            momentum_skip_days=skip)
        nav, _ = simulate_momentum_bot(
            dev_prices, tickers, momentum, trend_ok, vol,
            target_vol=TARGET_VOL, halt_cooldown_days=63, rebalance_freq=freq)
        m = summarize(nav / nav.iloc[0])
        results.append({
            "momentum_lookback": mom_lb, "momentum_skip_days": skip,
            "rebalance_freq": freq, **m,
        })

    df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    out_dir = Path(__file__).resolve().parent.parent.parent / "reports" / "daily"
    df.to_csv(out_dir / "tuning_grid2_dev_only.csv", index=False)

    print(f"Swept {len(df)} combinations (round 2) on the DEVELOPMENT period only.")
    print()
    print(df.round(4).to_string(index=False))
    print()
    best = df.iloc[0]
    print(f"Best: momentum_lookback={int(best.momentum_lookback)}, "
          f"skip_days={int(best.momentum_skip_days)}, rebalance_freq={best.rebalance_freq} "
          f"-> dev Sharpe {best.sharpe:.2f}, CAGR {best.cagr:.1%}, max_drawdown {best.max_drawdown:.1%}")


if __name__ == "__main__":
    main()
