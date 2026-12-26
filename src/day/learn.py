"""DAY engine's learning loop. Same champion/challenger idea as the DAILY
engine's src/daily/learn.py, but honestly adapted to the fact that there's
no dev/holdout split here - only ~60 days of free data, all of it. That
means a "promotion" here is weaker evidence than a DAILY promotion: it is
one-sample evidence, not out-of-sample evidence. Treat a promotion as "this
looks better on the one sample we have," not as proven.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from datetime import datetime

import pandas as pd

from src.day.data import load_intraday, DAY_UNIVERSE
from src.day.strategies import simulate_day
from src.common.learner import (
    Experiment, load_champion, save_champion, log_experiments, pick_promotion, perturb_grid,
)
from src.common.risk import DrawdownHalt, APPROVAL_GATES, kill_switch_engaged
from src.common.regime import intraday_regime

MIN_PROFIT_FACTOR_IMPROVEMENT = 0.02   # small deliberately - this sample is tiny, so demand
                                        # only a modest, plausible gain, not a dramatic one
DRAWDOWN_GUARD = APPROVAL_GATES["DAY"]["max_drawdown"]   # -8%

DEFAULT_PARAMS = {
    "vwap_pullback_buffer": 0.004, "late_day_momentum_threshold": 0.003, "breakeven_at_r": 1.0,
}
STEPS = {
    "vwap_pullback_buffer": [-0.001, 0.001],
    "late_day_momentum_threshold": [-0.001, 0.001],
    "breakeven_at_r": [-0.25, 0.25],
}
# breakeven_setups is a set, not a number - handled separately, not perturbed numerically
BREAKEVEN_SETUPS = {"VWAP_PULLBACK", "LATE_DAY"}

CHAMPION_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "day" / "champion_params.json"
LOG_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "day" / "experiment_log.csv"


def _score(params, bars, dates):
    halt = DrawdownHalt(limit=DRAWDOWN_GUARD)
    nav = 1.0
    worst_dd = 0.0
    all_trades = []
    for i, date in enumerate(dates):
        day_bars = bars[bars.index.date == date]
        drawdown = halt.update(nav, i)
        worst_dd = min(worst_dd, drawdown)
        entries_allowed = not halt.halted
        day_pnl, trades = simulate_day(
            day_bars, entries_allowed=entries_allowed,
            vwap_pullback_buffer=params["vwap_pullback_buffer"],
            late_day_momentum_threshold=params["late_day_momentum_threshold"],
            breakeven_at_r=params["breakeven_at_r"], breakeven_setups=BREAKEVEN_SETUPS)
        nav *= (1 + day_pnl)
        all_trades.extend(trades)

    total_return = nav - 1.0
    n_trades = len(all_trades)
    wins = sum(t["net_return"] for t in all_trades if t["net_return"] > 0)
    losses = -sum(t["net_return"] for t in all_trades if t["net_return"] < 0)
    profit_factor = (wins / losses) if losses > 0 else (10.0 if wins > 0 else 0.0)

    guard_ok = worst_dd >= DRAWDOWN_GUARD and n_trades >= 20   # enough trades to mean anything
    detail = f"total_return={total_return:+.2%}, max_drawdown={worst_dd:.1%}, n_trades={n_trades}"
    return profit_factor, guard_ok, detail


def main():
    bars = load_intraday(DAY_UNIVERSE[0])
    dates = sorted(set(bars.index.date))

    champion_params = {k: v for k, v in load_champion(CHAMPION_PATH, DEFAULT_PARAMS).items()
                        if not k.startswith("_")}

    champ_score, champ_guard, champ_detail = _score(champion_params, bars, dates)
    champion_exp = Experiment(champion_params, champ_score, champ_guard, champ_detail, is_champion=True)

    candidates = perturb_grid(champion_params, STEPS)
    challengers = []
    for cand in candidates:
        score, guard_ok, detail = _score(cand, bars, dates)
        challengers.append(Experiment(cand, score, guard_ok, detail))

    winner = pick_promotion(champion_exp, challengers, MIN_PROFIT_FACTOR_IMPROVEMENT)

    print("=" * 70)
    print(f"DAY ENGINE - LEARNING RUN ({DAY_UNIVERSE[0]}, {len(dates)} sessions - the whole sample, "
          f"there's no holdout to protect here)")
    print("=" * 70)
    if kill_switch_engaged("DAY"):
        print("KILL SWITCH ENGAGED - this would block live entries, but learning/backtesting "
              "still runs since it's historical.")
    print(f"Champion: {champion_params}")
    print(f"  profit factor {champ_score:.3f}, {champ_detail}")
    print(f"\nTested {len(challengers)} nearby challengers:")
    for e in challengers:
        flag = "GUARD FAILED" if not e.guard_ok else ""
        print(f"  {e.params} -> profit factor {e.score:.3f}, {e.guard_detail} {flag}")

    if winner:
        print(f"\nPROMOTED: {winner.params} (profit factor {champ_score:.3f} -> {winner.score:.3f})")
        save_champion(CHAMPION_PATH, winner.params,
                      reason=f"profit factor +{winner.score - champ_score:.3f} on the only sample available")
    else:
        print(f"\nNo promotion: nothing beat the champion by >= {MIN_PROFIT_FACTOR_IMPROVEMENT} "
              f"profit factor while respecting the {DRAWDOWN_GUARD:.0%} drawdown guard and a "
              f"minimum trade count. Champion unchanged.")
        if not CHAMPION_PATH.exists():
            save_champion(CHAMPION_PATH, champion_params, reason="seeded baseline, no promotion this run")

    log_experiments(LOG_PATH, "DAY", datetime.now().isoformat(timespec="seconds"),
                     [champion_exp] + challengers, winner=winner)
    print(f"\nLogged to {LOG_PATH}")
    print("Honest limit: this is one 60-day sample, not out-of-sample evidence like the DAILY "
          "engine's holdout. A promotion here is 'looked better on what we have,' not proof it "
          "generalizes. Run `python -m src.day.run` to see the current champion's full report.")


if __name__ == "__main__":
    main()
