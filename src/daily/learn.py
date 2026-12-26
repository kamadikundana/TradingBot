"""DAILY engine's learning loop: propose nearby parameter variations, test
each on DEVELOPMENT data only (the 2-year holdout is never touched here -
spending it on every automated attempt would destroy its value as a final,
honest test), log every attempt, and promote a challenger only if it
clearly beats the current champion and still respects the 12% drawdown
limit.

Run this occasionally (e.g. monthly), not on every backtest - repeatedly
re-testing against the same development window and promoting on small
gains is how a search overfits. `src.daily.run` always reports the CURRENT
champion's held-out performance, so you see the real, honest result of
whatever got promoted here - just not on every single run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from datetime import datetime

import pandas as pd

from src.daily.data import load_ohlc, common_history
from src.daily.strategies import compute_signals, simulate_momentum_bot
from src.daily.metrics import summarize
from src.common.learner import (
    Experiment, load_champion, save_champion, log_experiments, pick_promotion, perturb_grid,
)

HOLDOUT_YEARS = 2
MIN_SHARPE_IMPROVEMENT = 0.01     # a promotion has to clear this bar, not just edge ahead
DRAWDOWN_GUARD = -0.12            # your hard limit - a challenger that breaches it never promotes

DEFAULT_PARAMS = {
    "momentum_lookback": 126, "momentum_skip_days": 21, "trend_sma": 200, "target_vol": 0.10,
}
STEPS = {
    "momentum_lookback": [-21, 21],
    "momentum_skip_days": [-7, 7],
    "trend_sma": [-25, 25],
}

CHAMPION_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "daily" / "champion_params.json"
LOG_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "daily" / "experiment_log.csv"


def _dev_prices():
    high, low, prices = load_ohlc()
    prices = common_history(prices)
    holdout_start = prices.index.max() - pd.DateOffset(years=HOLDOUT_YEARS)
    return prices.loc[prices.index < holdout_start], list(prices.columns)


def _score(params, dev_prices, tickers):
    momentum, trend_ok, vol = compute_signals(
        dev_prices, momentum_lookback=params["momentum_lookback"],
        trend_sma=params["trend_sma"], momentum_skip_days=params["momentum_skip_days"])
    nav, _ = simulate_momentum_bot(
        dev_prices, tickers, momentum, trend_ok, vol,
        target_vol=params["target_vol"], halt_cooldown_days=63)
    m = summarize(nav / nav.iloc[0])
    guard_ok = m["max_drawdown"] >= DRAWDOWN_GUARD and m["total_return"] > 0
    detail = f"max_drawdown={m['max_drawdown']:.1%}, total_return={m['total_return']:+.1%}"
    return m["sharpe"], guard_ok, detail


def main():
    dev_prices, tickers = _dev_prices()
    champion_params = {k: v for k, v in load_champion(CHAMPION_PATH, DEFAULT_PARAMS).items()
                        if not k.startswith("_")}

    champ_score, champ_guard, champ_detail = _score(champion_params, dev_prices, tickers)
    champion_exp = Experiment(champion_params, champ_score, champ_guard, champ_detail, is_champion=True)

    candidates = perturb_grid(champion_params, STEPS)
    challengers = []
    for cand in candidates:
        score, guard_ok, detail = _score(cand, dev_prices, tickers)
        challengers.append(Experiment(cand, score, guard_ok, detail))

    winner = pick_promotion(champion_exp, challengers, MIN_SHARPE_IMPROVEMENT)

    print("=" * 70)
    print("DAILY ENGINE - LEARNING RUN (development data only, holdout untouched)")
    print("=" * 70)
    print(f"Champion: {champion_params}")
    print(f"  dev Sharpe {champ_score:.3f}, {champ_detail}")
    print(f"\nTested {len(challengers)} nearby challengers:")
    for e in challengers:
        flag = "GUARD FAILED" if not e.guard_ok else ""
        print(f"  {e.params} -> Sharpe {e.score:.3f}, {e.guard_detail} {flag}")

    if winner:
        print(f"\nPROMOTED: {winner.params} (Sharpe {champ_score:.3f} -> {winner.score:.3f}, "
              f"+{winner.score - champ_score:.3f}, clears the {MIN_SHARPE_IMPROVEMENT} bar)")
        save_champion(CHAMPION_PATH, winner.params,
                      reason=f"Sharpe +{winner.score - champ_score:.3f} over previous champion on dev data")
    else:
        print(f"\nNo promotion: nothing beat the champion by >= {MIN_SHARPE_IMPROVEMENT} Sharpe "
              f"while respecting the {DRAWDOWN_GUARD:.0%} drawdown guard. Champion unchanged.")
        if not CHAMPION_PATH.exists():
            save_champion(CHAMPION_PATH, champion_params, reason="seeded baseline, no promotion this run")

    log_experiments(LOG_PATH, "DAILY", datetime.now().isoformat(timespec="seconds"),
                     [champion_exp] + challengers, winner=winner)
    print(f"\nLogged to {LOG_PATH}")
    print("Reminder: this champion has NOT been re-checked against the held-out 2 years yet - "
          "run `python -m src.daily.run` to see its real, honest holdout performance.")


if __name__ == "__main__":
    main()
