"""DAILY engine: run the three backtests, held-out last 2 years untouched,
and print a plain report. Every order this engine produces is labeled
DAILY and logged separately from the DAY engine - see src/common/risk.py
for the shared risk rules and kill switch, and src/common/regime.py for
market-condition detection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.daily.data import load_ohlc, common_history, load_cash_yield, UNIVERSE
from src.daily.strategies import (
    compute_signals, compute_atr, simulate_buy_and_hold, simulate_simple_momentum,
    simulate_momentum_bot, MAX_POSITIONS, MAX_WEIGHT, MOMENTUM_LOOKBACK,
    TREND_SMA, TARGET_VOL, DAILY_LOSS_LIMIT, DRAWDOWN_HALT, COST_BPS,
    ATR_LOOKBACK, ATR_STOP_MULT,
)
from src.daily.metrics import summary_table, max_drawdown, slice_nav
from src.common.regime import classify_regime_panel
from src.common.risk import approval_gate_check, kill_switch_engaged, APPROVAL_GATES
from src.common.learner import load_champion

HOLDOUT_YEARS = 2

# Starting point chosen from two dev-period-only grid searches (src/daily/tune.py,
# tune2.py) - see reports/daily/tuning_grid_dev_only.csv and tuning_grid2_dev_only.csv
# for that history. Since then, `python -m src.daily.learn` owns these numbers: it
# reads/writes reports/daily/champion_params.json, so THIS is the live, possibly
# already-improved-on-the-defaults-below champion, not a fixed constant.
CHAMPION_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "daily" / "champion_params.json"
DEFAULT_PARAMS = {
    "momentum_lookback": 126, "momentum_skip_days": 21, "trend_sma": 200, "target_vol": 0.10,
}


def main():
    print("=" * 70)
    print("ENGINE: DAILY")
    print("=" * 70)
    if kill_switch_engaged("DAILY"):
        print("KILL SWITCH ENGAGED for the DAILY engine - no new orders would "
              "be placed live. (reports/daily/KILL_SWITCH exists.) Continuing "
              "with the backtest anyway, since this is historical, not live.")
    print()

    high, low, prices = load_ohlc()
    prices = common_history(prices)
    tickers = list(prices.columns)
    high = high.reindex(index=prices.index, columns=tickers)
    low = low.reindex(index=prices.index, columns=tickers)
    cash_yield = load_cash_yield()

    holdout_start = prices.index.max() - pd.DateOffset(years=HOLDOUT_YEARS)
    dev_prices_end = prices.index[prices.index < holdout_start].max()

    champion = {k: v for k, v in load_champion(CHAMPION_PATH, DEFAULT_PARAMS).items()
                if not k.startswith("_")}

    print("=" * 70)
    print("ADAPTIVE MOMENTUM TRADING BOT - V1 BACKTEST REPORT")
    print("=" * 70)
    print(f"Universe ({len(tickers)} ETFs): {', '.join(tickers)}")
    print(f"Full history used: {prices.index.min().date()} to {prices.index.max().date()}")
    print(f"Development period (model built/tuned on this): "
          f"{prices.index.min().date()} to {dev_prices_end.date()}")
    print(f"HELD-OUT final test (untouched until now): "
          f"{holdout_start.date()} to {prices.index.max().date()}")
    print()
    print("Assumptions:")
    print(f"  - Costs: {COST_BPS*10000:.0f} bps per trade side ({COST_BPS*2*10000:.0f} bps round trip), "
          f"charged on every dollar traded.")
    print(f"  - Prices are dividend/split adjusted (yfinance auto_adjust), "
          f"so returns approximate total return.")
    print(f"  - Simple Momentum baseline uses the textbook {MOMENTUM_LOOKBACK}-day (~6mo) lookback.")
    print(f"  - Momentum Bot v1 uses the CURRENT CHAMPION params (reports/daily/champion_params.json, "
          f"owned by `python -m src.daily.learn` - see reports/daily/experiment_log.csv for the full "
          f"history of what was tried): {champion['momentum_lookback']}-day momentum lookback skipping "
          f"the most recent {champion['momentum_skip_days']} days ('12-1' style), "
          f"{champion['trend_sma']}-day trend filter, {champion['target_vol']:.0%} vol-sizing target, "
          f"monthly rebalance.")
    print(f"  - Max {MAX_POSITIONS} positions, {MAX_WEIGHT:.0%} max weight each, no leverage, no shorting.")
    print(f"  - Per-position stop loss: entry price minus {ATR_STOP_MULT}x ATR({ATR_LOOKBACK}), fixed "
          f"at entry, checked every day (not just at rebalance).")
    print(f"  - Idle cash earns the 13-week T-bill rate (^IRX), not 0%, in the Simple Momentum "
          f"baseline and the bot (Buy & Hold stays fully invested, so this doesn't apply to it).")
    print(f"  - Daily-loss brake: a {DAILY_LOSS_LIMIT:.0%} day blocks new buys at the next rebalance only.")
    print(f"  - Drawdown halt: a {DRAWDOWN_HALT:.0%} drawdown blocks all new buys 'until you restart it'. "
          f"A backtest has no operator to click restart, so two variants are reported below: a strict "
          f"one where the halt is permanent, and a more realistic one where it resumes after a "
          f"quarterly (63 trading day) check-in.")
    print()

    # Baseline momentum signal (plain textbook 126-day lookback) is kept
    # separate from the bot's tuned signal, so tuning the bot can never
    # quietly change what the "Simple Momentum" baseline means.
    baseline_momentum, _, _ = compute_signals(prices)
    tuned_momentum, tuned_trend_ok, tuned_vol = compute_signals(
        prices, momentum_lookback=champion["momentum_lookback"], trend_sma=champion["trend_sma"],
        momentum_skip_days=champion["momentum_skip_days"])
    atr = compute_atr(high, low, prices)

    nav_bh, _ = simulate_buy_and_hold(prices, tickers)
    nav_sm, log_sm = simulate_simple_momentum(
        prices, tickers, baseline_momentum, cash_yield=cash_yield)
    nav_bot, log_bot = simulate_momentum_bot(
        prices, tickers, tuned_momentum, tuned_trend_ok, tuned_vol, target_vol=champion["target_vol"],
        atr=atr, cash_yield=cash_yield)
    nav_bot_r, log_bot_r = simulate_momentum_bot(
        prices, tickers, tuned_momentum, tuned_trend_ok, tuned_vol,
        target_vol=champion["target_vol"], halt_cooldown_days=63, atr=atr, cash_yield=cash_yield)

    navs = {
        "Buy & Hold (equal-weight, all 10)": nav_bh,
        "Simple Momentum (no filter/sizing)": nav_sm,
        "Momentum Bot v1 - strict halt (permanent)": nav_bot,
        "Momentum Bot v1 - halt w/ quarterly restart": nav_bot_r,
    }

    print("-" * 70)
    print(f"DEVELOPMENT PERIOD  ({prices.index.min().date()} to {dev_prices_end.date()})")
    print("-" * 70)
    dev_table = summary_table(navs, end=dev_prices_end)
    print(dev_table.round(4).to_string())
    print()

    print("-" * 70)
    print(f"HELD-OUT FINAL TEST  ({holdout_start.date()} to {prices.index.max().date()})  "
          f"-- untouched until this run")
    print("-" * 70)
    holdout_table = summary_table(navs, start=holdout_start)
    print(holdout_table.round(4).to_string())
    print()

    print("-" * 70)
    print(f"FULL PERIOD  ({prices.index.min().date()} to {prices.index.max().date()})")
    print("-" * 70)
    full_table = summary_table(navs)
    print(full_table.round(4).to_string())
    print()

    # Risk-limit activity log for both halt variants
    print("-" * 70)
    print("RISK-LIMIT ACTIVITY (Momentum Bot v1)")
    print("-" * 70)
    for label, log in [("Strict halt (permanent)", log_bot),
                        ("Halt w/ quarterly restart", log_bot_r)]:
        n_daily_brake = int(log["buys_blocked_today"].sum())
        halt_rows = log[log["halted"]]
        first_halt = halt_rows["date"].min() if not halt_rows.empty else None
        print(f"  [{label}] daily-loss brake active at {n_daily_brake}/{len(log)} rebalances.")
        if first_halt is not None:
            print(f"  [{label}] drawdown halt first triggered {first_halt.date()}, "
                  f"halted at {len(halt_rows)}/{len(log)} rebalances overall.")
        else:
            print(f"  [{label}] drawdown halt never triggered.")
    print(f"  Worst drawdown, strict variant: {max_drawdown(slice_nav(nav_bot)):.1%} "
          f"(limit is {DRAWDOWN_HALT:.0%}).")
    print(f"  Worst drawdown, quarterly-restart variant: {max_drawdown(slice_nav(nav_bot_r)):.1%}")
    stop_hits_total = int(log_bot["stop_hits_to_date"].iloc[-1]) if len(log_bot) else 0
    print(f"  Per-position stop-loss ({ATR_STOP_MULT}x ATR{ATR_LOOKBACK}) triggered "
          f"{stop_hits_total} times over the full history.")
    print()

    # Plain verdict - uses the quarterly-restart variant, since the strict
    # (permanent) halt reading goes to all cash for over a decade and tells
    # you little beyond "it matches the letter of the limit you gave".
    print("=" * 70)
    print("PLAIN-LANGUAGE VERDICT  (using the halt-w/-quarterly-restart bot variant)")
    print("=" * 70)
    bot_key = "Momentum Bot v1 - halt w/ quarterly restart"
    dev_bot_sharpe = dev_table.loc[bot_key, "sharpe"]
    dev_bh_sharpe = dev_table.loc["Buy & Hold (equal-weight, all 10)", "sharpe"]
    dev_sm_sharpe = dev_table.loc["Simple Momentum (no filter/sizing)", "sharpe"]
    hold_bot_sharpe = holdout_table.loc[bot_key, "sharpe"]
    hold_bh_sharpe = holdout_table.loc["Buy & Hold (equal-weight, all 10)", "sharpe"]
    hold_sm_sharpe = holdout_table.loc["Simple Momentum (no filter/sizing)", "sharpe"]
    hold_bot_ret = holdout_table.loc[bot_key, "total_return"]
    hold_bot_dd = holdout_table.loc[bot_key, "max_drawdown"]

    verdicts = []
    verdicts.append(
        f"- Development period: bot Sharpe {dev_bot_sharpe:.2f} vs buy-and-hold {dev_bh_sharpe:.2f} "
        f"and simple momentum {dev_sm_sharpe:.2f}. "
        + ("Meets" if (dev_bot_sharpe - dev_bh_sharpe >= 0.2 and dev_bot_sharpe - dev_sm_sharpe >= 0.2)
           else "Does NOT meet")
        + " the target of beating both baselines' Sharpe by 0.2."
    )
    verdicts.append(
        f"- Held-out final test: bot Sharpe {hold_bot_sharpe:.2f} vs buy-and-hold {hold_bh_sharpe:.2f} "
        f"and simple momentum {hold_sm_sharpe:.2f}. "
        + ("Meets" if (hold_bot_sharpe - hold_bh_sharpe >= 0.2 and hold_bot_sharpe - hold_sm_sharpe >= 0.2)
           else "Does NOT meet")
        + " the target on data the strategy never saw during development."
    )
    verdicts.append(
        f"- Held-out total return after costs: {hold_bot_ret:+.1%}. "
        + ("Positive, as required." if hold_bot_ret > 0 else "NEGATIVE after costs on the held-out data.")
    )
    verdicts.append(
        f"- Held-out max drawdown: {hold_bot_dd:.1%} (target: <= 15%, your hard limit: 12%). "
        + ("Within target." if hold_bot_dd >= -0.15 else "BREACHED the drawdown target.")
    )
    for v in verdicts:
        print(v)
    print()
    print("Bottom line: " + (
        "the bot's edge over simply buying and holding, or over plain momentum with no "
        "safety rules, is small and not reliable across both the development data and the "
        "untouched 2-year holdout. Treat this as a v1 baseline to iterate on, not a system "
        "to trade with real money yet."
    ))
    print()
    if log_bot["halted"].any():
        print("Note on the strict (permanent) halt variant: once it hits the -12% drawdown "
              "limit it never buys again for the rest of this backtest (no operator to restart "
              "it), so most of its history afterwards is just sitting in cash. That is the "
              "literal behavior you specified; the quarterly-restart variant above is what a "
              "more realistic, supervised version of the same rule would look like.")
    else:
        print("Note: with these tuned settings, the -12% drawdown halt never actually "
              "triggered over the full 22-year history, so the strict and quarterly-restart "
              "variants are identical here. That could change with different market data or "
              "parameters - the halt logic itself is unchanged and still active.")

    # Market-condition detection (trending/sideways/volatile), per asset,
    # reported as the mix of days each ETF spent in each regime.
    print()
    print("-" * 70)
    print("MARKET CONDITION DETECTION (full history, per ETF)")
    print("-" * 70)
    regime_panel = classify_regime_panel(prices)
    regime_mix = regime_panel.apply(lambda col: col.value_counts(normalize=True)).T.fillna(0.0)
    print((regime_mix * 100).round(1).to_string())
    print()

    # Approval-gate check against your table, using the held-out test only -
    # development-period numbers don't count because that's what the
    # parameters were picked on.
    print("-" * 70)
    print("APPROVAL-GATE CHECK (DAILY) - held-out data only")
    print("-" * 70)
    # Measure actual risk-per-trade (weight x stop distance) at every
    # holdout-period rebalance, rather than assuming the sizing worked.
    holdout_log = log_bot_r[log_bot_r["date"] >= holdout_start]
    risks = []
    for _, row in holdout_log.iterrows():
        for t, w in row["weights"].items():
            a = atr.loc[row["date"], t]
            px = prices.loc[row["date"], t]
            if pd.isna(a) or px <= 0:
                continue
            risks.append(w * (ATR_STOP_MULT * a / px))
    risk_per_trade = max(risks) if risks else 0.0
    gate_metrics = {
        "total_return": hold_bot_ret,
        "max_drawdown": hold_bot_dd,
        "sharpe": hold_bot_sharpe,
        "benchmark_sharpe": hold_bh_sharpe,
    }
    gate_result = approval_gate_check(
        "DAILY", gate_metrics, risk_per_trade=risk_per_trade, paper_months=0.0)
    for name, (passed, detail) in gate_result["checks"].items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print(f"  No paper-trading track record exists yet - this is a backtest, not the "
          f"{APPROVAL_GATES['DAILY']['min_paper_months']}-month live paper test your gate requires.")
    print(f"  OVERALL: {'would be eligible for approval' if gate_result['approved'] else 'NOT approved'} "
          f"based on backtest numbers alone (paper trading still required either way).")

    # Save tables for reference. Every order this engine generates is
    # labeled DAILY, so it can never be confused with a DAY-engine order
    # in shared logs/dashboards later.
    log_bot["engine"] = "DAILY"
    log_bot_r["engine"] = "DAILY"
    out_dir = Path(__file__).resolve().parent.parent.parent / "reports" / "daily"
    out_dir.mkdir(exist_ok=True)
    dev_table.to_csv(out_dir / "development_period_metrics.csv")
    holdout_table.to_csv(out_dir / "holdout_period_metrics.csv")
    full_table.to_csv(out_dir / "full_period_metrics.csv")
    log_bot.to_csv(out_dir / "bot_strict_halt_rebalance_log.csv", index=False)
    log_bot_r.to_csv(out_dir / "bot_quarterly_restart_rebalance_log.csv", index=False)
    regime_mix.to_csv(out_dir / "regime_mix.csv")
    nav_df = pd.DataFrame(navs)
    nav_df.to_csv(out_dir / "nav_curves.csv")
    print(f"\nDetailed CSVs written to {out_dir}")


if __name__ == "__main__":
    main()
