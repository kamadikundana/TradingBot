"""DAY engine: backtest the three intraday setups on free 5-minute bars,
print a plain report, and check it against your approval-gate table.

Every order this engine produces is labeled DAY and logged separately
from the DAILY engine; it shares the same risk module and kill switch
(src/common/risk.py) but its own drawdown limit (8%) and risk-per-trade
limit (0.5%), per your table.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.day.data import load_intraday, DAY_UNIVERSE, INTERVAL
from src.day.strategies import simulate_day, RISK_PER_TRADE, COST_BPS
from src.common.risk import (
    DrawdownHalt, APPROVAL_GATES, approval_gate_check, kill_switch_engaged,
)
from src.common.regime import intraday_regime
from src.common.learner import load_champion

CHAMPION_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "day" / "champion_params.json"
DEFAULT_PARAMS = {
    "vwap_pullback_buffer": 0.004, "late_day_momentum_threshold": 0.003, "breakeven_at_r": 1.0,
}


def run_for_ticker(ticker, champion):
    bars = load_intraday(ticker)
    dates = sorted(set(bars.index.date))

    gate = APPROVAL_GATES["DAY"]
    halt = DrawdownHalt(limit=gate["max_drawdown"])  # no cooldown modeled yet - see report
    nav = 1.0
    nav_series = []
    all_trades = []
    daily_returns = []

    for i, date in enumerate(dates):
        day_bars = bars[bars.index.date == date]
        regime_today = intraday_regime(day_bars).mode()
        regime_label = regime_today.iloc[0] if not regime_today.empty else "unknown"

        drawdown = halt.update(nav, i)
        entries_allowed = not halt.halted and not kill_switch_engaged("DAY")

        day_pnl, trades = simulate_day(
            day_bars, entries_allowed=entries_allowed,
            vwap_pullback_buffer=champion["vwap_pullback_buffer"],
            late_day_momentum_threshold=champion["late_day_momentum_threshold"],
            breakeven_at_r=champion["breakeven_at_r"])
        nav *= (1 + day_pnl)
        nav_series.append({"date": date, "nav": nav, "day_pnl": day_pnl,
                            "regime": regime_label, "halted": halt.halted,
                            "n_trades": len(trades), "drawdown": drawdown})
        daily_returns.append(day_pnl)
        for t in trades:
            t["date"] = date
            t["engine"] = "DAY"
            t["ticker"] = ticker
            all_trades.append(t)

    nav_df = pd.DataFrame(nav_series)
    trades_df = pd.DataFrame(all_trades)
    return nav_df, trades_df


def main():
    print("=" * 70)
    print("ENGINE: DAY")
    print("=" * 70)
    if kill_switch_engaged("DAY"):
        print("KILL SWITCH ENGAGED for the DAY engine - no new entries would be "
              "placed live. (reports/day/KILL_SWITCH exists.) Continuing with "
              "the backtest anyway, since this is historical, not live.")
    print()
    print(f"Universe: {DAY_UNIVERSE} | bar interval: {INTERVAL} | source: yfinance (free, limited history)")
    print(f"Setups: opening-range breakout, VWAP pullback, late-day momentum - "
          f"long-only, flat before the close, one position at a time.")
    print(f"Risk per trade: {RISK_PER_TRADE:.1%} of capital (sized from entry-to-stop distance).")
    print(f"Costs: {COST_BPS*10000:.1f} bps per side ({COST_BPS*2*10000:.1f} bps round trip).")

    champion = {k: v for k, v in load_champion(CHAMPION_PATH, DEFAULT_PARAMS).items()
                if not k.startswith("_")}
    print(f"Current champion params (reports/day/champion_params.json, owned by "
          f"`python -m src.day.learn`): {champion}")
    print()

    out_dir = Path(__file__).resolve().parent.parent.parent / "reports" / "day"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ticker in DAY_UNIVERSE:
        nav_df, trades_df = run_for_ticker(ticker, champion)
        n_days = len(nav_df)
        n_trades = len(trades_df)
        total_return = nav_df["nav"].iloc[-1] - 1.0 if n_days else 0.0
        max_dd = nav_df["drawdown"].min() if n_days else 0.0

        wins = trades_df[trades_df["net_return"] > 0]["net_return"].sum() if n_trades else 0.0
        losses = -trades_df[trades_df["net_return"] < 0]["net_return"].sum() if n_trades else 0.0
        profit_factor = (wins / losses) if losses > 0 else float("inf") if wins > 0 else 0.0
        win_rate = (trades_df["net_return"] > 0).mean() if n_trades else 0.0

        print("-" * 70)
        print(f"{ticker}: {n_days} sessions backtested, {n_trades} trades taken")
        print("-" * 70)
        print(f"  Total return: {total_return:+.2%}")
        print(f"  Max drawdown: {max_dd:.2%} (limit {APPROVAL_GATES['DAY']['max_drawdown']:.0%})")
        print(f"  Win rate: {win_rate:.1%}  |  Profit factor: {profit_factor:.2f} "
              f"(needs >= {APPROVAL_GATES['DAY']['min_profit_factor']})")
        if n_trades:
            print(f"  Trades by setup: {trades_df['setup'].value_counts().to_dict()}")
            print(f"  Trades by exit reason: {trades_df['exit_reason'].value_counts().to_dict()}")
        print(f"  Days spent trending / sideways / volatile: "
              f"{(nav_df['regime'] == 'trending').sum()} / "
              f"{(nav_df['regime'] == 'sideways').sum()} / "
              f"{(nav_df['regime'] == 'volatile').sum()}")
        print(f"  Days the 8% drawdown halt was active: {int(nav_df['halted'].sum())}")
        print()

        print("APPROVAL-GATE CHECK (DAY):")
        paper_months = n_days / 21  # ~21 trading days/month
        gate_metrics = {"total_return": total_return, "max_drawdown": max_dd,
                         "profit_factor": profit_factor}
        gate_result = approval_gate_check(
            "DAY", gate_metrics, risk_per_trade=RISK_PER_TRADE,
            paper_months=paper_months, paper_trades=n_trades)
        for name, (passed, detail) in gate_result["checks"].items():
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
        print(f"  OVERALL: {'would be eligible' if gate_result['approved'] else 'NOT approved'} "
              f"- {n_days} sessions of free intraday data is a proof of concept, not a "
              f"real paper-trading track record.")
        print()

        nav_df.to_csv(out_dir / f"{ticker}_nav.csv", index=False)
        trades_df.to_csv(out_dir / f"{ticker}_trades.csv", index=False)

    print(f"Detailed CSVs written to {out_dir}")
    print()
    print("HONEST CAVEAT: this backtest covers ~60 days of 5-minute bars because "
          "that's all free data gives. Your gate asks for 3 months and 200+ live "
          "paper trades before a Day market goes live - this run cannot clear that "
          "bar on its own, and the strategy rules themselves haven't been tuned at "
          "all yet (no dev/holdout split was even possible with this little data).")


if __name__ == "__main__":
    main()
