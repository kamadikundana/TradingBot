"""DAILY engine - LIVE (paper) execution.

Run this once per trading day, after the close (or any time before the next
open). It does not change the strategy logic in src/daily/strategies.py at
all - it reuses compute_signals/compute_atr exactly as the backtest does,
applies the same vol-sizing formula, and the same DrawdownHalt class from
src/common/risk.py, so "what the bot decides" stays identical between
backtest and live. What's new here is everything a backtest doesn't need:
fetching live data, checking a kill switch, a daily-loss brake, persisting
risk state across days, and actually placing paper orders at Alpaca.

Safety:
- src/common/alpaca_client.py refuses to run against anything but an Alpaca
  PAPER account (checked every run).
- The kill switch (reports/daily/KILL_SWITCH) blocks ALL new orders if present.
- Running this twice on the same day is a no-op for the rebalance step
  (duplicate-order protection) - only the daily stop-loss check re-runs.
- Stale data (no fresh bar for the last few calendar days) aborts before
  placing anything.
"""
import json
import sys
from datetime import datetime, timedelta, date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.daily.data import common_history, UNIVERSE
from src.daily.strategies import (
    compute_signals, compute_atr, _rebalance_dates,
    MAX_POSITIONS, MAX_WEIGHT, DAILY_LOSS_LIMIT, DRAWDOWN_HALT, ATR_STOP_MULT,
)
from src.common.learner import load_champion
from src.common.risk import DrawdownHalt, kill_switch_engaged
from src.common.alpaca_client import (
    assert_paper_account, fetch_daily_bars, get_equity_and_positions, submit_market_order,
    AlpacaNotConfigured,
)

ROOT = Path(__file__).resolve().parent.parent.parent
CHAMPION_PATH = ROOT / "reports" / "daily" / "champion_params.json"
STATE_PATH = ROOT / "reports" / "daily" / "live_state.json"
ORDERS_LOG = ROOT / "reports" / "daily" / "live_orders.csv"
DEFAULT_PARAMS = {
    "momentum_lookback": 126, "momentum_skip_days": 21, "trend_sma": 200, "target_vol": 0.10,
}
STALE_DAYS = 5         # abort if the latest bar is older than this
LOOKBACK_DAYS = 500    # enough calendar days to cover trend_sma + momentum_lookback + ATR warmup


def _load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"peak_equity": None, "halted": False, "halt_start_ordinal": None,
            "positions": {}, "last_run_date": None}


def _save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def _log_order(rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["engine"] = "DAILY"
    ORDERS_LOG.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ORDERS_LOG, mode="a", header=not ORDERS_LOG.exists(), index=False)


def _fetch_wide(symbols, start):
    raw = fetch_daily_bars(symbols, start=start)
    close = raw["close"].unstack(level=0)
    high = raw["high"].unstack(level=0)
    low = raw["low"].unstack(level=0)
    for df in (close, high, low):
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return close, high, low


def main():
    print("=" * 70)
    print("DAILY ENGINE - LIVE (PAPER) RUN")
    print("=" * 70)

    try:
        account = assert_paper_account()
    except AlpacaNotConfigured as e:
        print(f"NOT CONFIGURED: {e}")
        return
    print(f"Alpaca paper account {account.account_number}: equity ${float(account.equity):,.2f}")

    if kill_switch_engaged("DAILY"):
        print("KILL SWITCH ENGAGED (reports/daily/KILL_SWITCH exists) - no new orders. Exiting.")
        return

    champion = {k: v for k, v in load_champion(CHAMPION_PATH, DEFAULT_PARAMS).items()
                if not k.startswith("_")}
    print(f"Champion params: {champion}")

    start = datetime.now() - timedelta(days=LOOKBACK_DAYS)
    close, high, low = _fetch_wide(UNIVERSE, start)
    close = common_history(close)
    tickers = list(close.columns)
    high = high.reindex(index=close.index, columns=tickers)
    low = low.reindex(index=close.index, columns=tickers)

    today = close.index.max()
    if (pd.Timestamp.now().normalize() - today).days > STALE_DAYS:
        print(f"ABORTING: latest bar is {today.date()}, more than {STALE_DAYS} days old. "
              f"Stale data - refusing to trade on it.")
        return
    print(f"Latest bar date: {today.date()}")

    state = _load_state()
    equity, last_equity, alpaca_positions = get_equity_and_positions()

    today_str = today.date().isoformat()
    already_ran_today = state.get("last_run_date") == today_str
    if already_ran_today:
        print("Already ran today - skipping the rebalance step (duplicate-order protection). "
              "Still checking per-position stops below.")

    # --- daily-loss brake ---
    day_ret = (equity / last_equity - 1.0) if last_equity else 0.0
    buys_blocked_today = day_ret <= DAILY_LOSS_LIMIT
    if buys_blocked_today:
        print(f"Daily-loss brake ACTIVE: today's P&L {day_ret:+.2%} <= {DAILY_LOSS_LIMIT:.0%}. "
              f"No new buys today.")

    # --- drawdown halt (state persisted across days) ---
    halt = DrawdownHalt(limit=DRAWDOWN_HALT, resume_after_days=63)
    halt.peak = state["peak_equity"] or equity
    halt.halted = state["halted"]
    halt.halt_start_i = state["halt_start_ordinal"]
    drawdown = halt.update(equity, today.toordinal())
    print(f"Drawdown from peak: {drawdown:.1%} (limit {DRAWDOWN_HALT:.0%}). "
          f"{'HALTED - no new buys.' if halt.halted else 'Not halted.'}")

    orders_placed = []

    # --- per-position stop-loss check, every day regardless of rebalance ---
    atr = compute_atr(high, low, close)
    for ticker, pos in list(state["positions"].items()):
        if ticker not in close.columns or ticker not in alpaca_positions:
            continue
        px = close.loc[today, ticker]
        if px <= pos["stop_price"]:
            qty = alpaca_positions.get(ticker, 0)
            if qty > 0:
                order = submit_market_order(ticker, qty, "sell", label="DAILY")
                orders_placed.append({"date": today_str, "symbol": ticker, "side": "sell",
                                       "qty": qty, "reason": "stop_loss", "order_id": str(order.id)})
                print(f"  STOP HIT: sold {ticker} ({qty} shares) - close {px:.2f} <= stop {pos['stop_price']:.2f}")
            del state["positions"][ticker]

    # --- monthly rebalance ---
    reb_dates = set(_rebalance_dates(close.index))
    if today in reb_dates and not already_ran_today:
        momentum, trend_ok, vol = compute_signals(
            close, momentum_lookback=champion["momentum_lookback"],
            trend_sma=champion["trend_sma"], momentum_skip_days=champion["momentum_skip_days"])
        mom = momentum.loc[today, tickers].dropna()
        elig_mask = (mom > 0) & trend_ok.loc[today, mom.index]
        eligible = mom[elig_mask].sort_values(ascending=False)
        picks = list(eligible.index[:MAX_POSITIONS])

        if halt.halted or buys_blocked_today:
            print("No new buys this rebalance (halted or daily-loss brake) - exits only.")
            target_weights = {}
            for ticker in list(state["positions"]):
                if ticker not in picks:
                    target_weights[ticker] = 0.0
        else:
            target_weights = {}
            for ticker in picks:
                v = vol.loc[today, ticker]
                w = MAX_WEIGHT if pd.isna(v) or v <= 0 else min(
                    MAX_WEIGHT, MAX_WEIGHT * (champion["target_vol"] / v))
                target_weights[ticker] = w

            # full rebalance: close anything not in the new target set
            for ticker, qty in alpaca_positions.items():
                if ticker not in target_weights and qty > 0:
                    order = submit_market_order(ticker, qty, "sell", label="DAILY")
                    orders_placed.append({"date": today_str, "symbol": ticker, "side": "sell",
                                           "qty": qty, "reason": "rebalance_exit", "order_id": str(order.id)})
                    state["positions"].pop(ticker, None)

            for ticker, w in target_weights.items():
                notional = round(w * equity, 2)
                if notional <= 1:
                    continue
                order = submit_market_order(ticker, notional, "buy", label="DAILY")
                orders_placed.append({"date": today_str, "symbol": ticker, "side": "buy",
                                       "notional": notional, "reason": "rebalance_entry",
                                       "order_id": str(order.id)})
                a = atr.loc[today, ticker]
                stop_price = close.loc[today, ticker] - ATR_STOP_MULT * a if not pd.isna(a) else None
                if stop_price is not None:
                    state["positions"][ticker] = {"stop_price": round(float(stop_price), 4)}
                print(f"  BUY {ticker}: target weight {w:.1%} (${notional:,.2f})")

        state["last_run_date"] = today_str
    elif today not in reb_dates:
        print("Not a rebalance day - only the stop-loss check above runs today.")

    state["peak_equity"] = halt.peak
    state["halted"] = halt.halted
    state["halt_start_ordinal"] = halt.halt_start_i
    _save_state(state)
    _log_order(orders_placed)

    print(f"\n{len(orders_placed)} order(s) placed this run. Logged to {ORDERS_LOG}")
    print("Reminder: this is Alpaca PAPER trading - no real money is involved.")


if __name__ == "__main__":
    main()
