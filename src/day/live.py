"""DAY engine - LIVE (paper) execution.

Run this once each morning; it loops, polling Alpaca for fresh intraday
bars every POLL_SECONDS, until the session's cutoff. It is NOT a copy of
src/day/strategies.py's simulate_day() - that function is written for a
backtest that already has the whole day's bars in hand, and decides a
"session end" from the data itself. A live run only ever has "bars so far,"
so this file re-implements the same three-setup decision rule bar-by-bar
against a fixed, persisted position state instead. It reuses `_vwap` and
`_position_fraction` from strategies.py directly, and the same constants
(OR_MINUTES, buffers, etc.), so the actual trading logic doesn't drift from
what was backtested - only the control flow around it is new.

Safety: same as src/daily/live.py - paper-account-only, kill switch
checked every poll, daily-loss brake and drawdown halt both enforced,
one position at a time, flat before the cutoff, no leverage/shorting.
"""
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.day.data import DAY_UNIVERSE
from src.day.strategies import (
    _vwap, _position_fraction, OR_MINUTES, LATE_DAY_MINUTES, CUTOFF_BUFFER_MINUTES,
    DAILY_LOSS_LIMIT,
)
from src.common.learner import load_champion
from src.common.risk import DrawdownHalt, kill_switch_engaged, APPROVAL_GATES
from src.common.alpaca_client import (
    assert_paper_account, fetch_intraday_bars, get_equity_and_positions, submit_market_order,
    AlpacaNotConfigured,
)

ROOT = Path(__file__).resolve().parent.parent.parent
CHAMPION_PATH = ROOT / "reports" / "day" / "champion_params.json"
STATE_PATH = ROOT / "reports" / "day" / "live_state.json"
ORDERS_LOG = ROOT / "reports" / "day" / "live_orders.csv"
DEFAULT_PARAMS = {
    "vwap_pullback_buffer": 0.004, "late_day_momentum_threshold": 0.003, "breakeven_at_r": 1.0,
}
BREAKEVEN_SETUPS = {"VWAP_PULLBACK", "LATE_DAY"}
DRAWDOWN_GUARD = APPROVAL_GATES["DAY"]["max_drawdown"]
RISK_PER_TRADE = APPROVAL_GATES["DAY"]["risk_per_trade"]

NY = ZoneInfo("America/New_York")
SESSION_OPEN = (9, 30)
SESSION_CLOSE = (16, 0)
POLL_SECONDS = 60     # how often to check for a new bar while the session is open
STALE_MINUTES = 15    # abort a poll if the latest bar is older than this


def _load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"date": None, "position": None, "setups_used_today": [], "halted": False,
            "peak_equity": None, "halt_start_ordinal": None}


def _save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def _log_order(row):
    row["engine"] = "DAY"
    df = pd.DataFrame([row])
    ORDERS_LOG.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ORDERS_LOG, mode="a", header=not ORDERS_LOG.exists(), index=False)


def _now_ny():
    return datetime.now(NY)


def _session_bounds(now):
    open_t = now.replace(hour=SESSION_OPEN[0], minute=SESSION_OPEN[1], second=0, microsecond=0)
    close_t = now.replace(hour=SESSION_CLOSE[0], minute=SESSION_CLOSE[1], second=0, microsecond=0)
    return open_t, close_t


def _decide(bars_so_far, state, now, champion, entries_allowed, ticker):
    """One decision step, mirroring simulate_day's per-bar logic exactly,
    just reading/writing persisted state instead of local loop variables."""
    bar = bars_so_far.iloc[-1]
    open_t, close_t = _session_bounds(now)
    cutoff = close_t - timedelta(minutes=CUTOFF_BUFFER_MINUTES)
    or_end = open_t + timedelta(minutes=OR_MINUTES)
    late_start = close_t - timedelta(minutes=LATE_DAY_MINUTES)
    day_open = bars_so_far["open"].iloc[0]
    vwap = _vwap(bars_so_far)
    v = vwap.iloc[-1]

    position = state["position"]
    if position is not None:
        gain = bar["high"] / position["entry_price"] - 1.0
        if position["setup"] in BREAKEVEN_SETUPS and gain >= champion["breakeven_at_r"] * position["initial_risk"]:
            position["stop"] = max(position["stop"], position["entry_price"])
        hit_stop = bar["low"] <= position["stop"]
        at_cutoff = now >= cutoff
        if hit_stop or at_cutoff:
            return {"action": "exit", "price": position["stop"] if hit_stop else bar["close"],
                    "reason": "stop" if hit_stop else "cutoff", "position": position}
        state["position"] = position
        return {"action": "hold"}

    if not entries_allowed or now >= cutoff or now < or_end:
        return {"action": "none"}

    or_bars = bars_so_far[bars_so_far.index < or_end]
    if or_bars.empty:
        return {"action": "none"}
    or_high, or_low = or_bars["high"].max(), or_bars["low"].min()

    if "ORB" not in state["setups_used_today"] and bar["close"] > or_high:
        frac, _ = _position_fraction(bar["close"], or_low)
        if frac > 0:
            return {"action": "enter", "setup": "ORB", "price": bar["close"], "stop": or_low, "size": frac}

    prev_high = bars_so_far["high"].iloc[-2] if len(bars_so_far) >= 2 else None
    if ("VWAP_PULLBACK" not in state["setups_used_today"] and bar["close"] > day_open
            and bar["close"] > v and (bar["low"] - v) / v <= champion["vwap_pullback_buffer"]
            and prev_high is not None and bar["close"] > prev_high):
        stop = v * (1 - champion["vwap_pullback_buffer"])
        frac, _ = _position_fraction(bar["close"], stop)
        if frac > 0:
            return {"action": "enter", "setup": "VWAP_PULLBACK", "price": bar["close"], "stop": stop, "size": frac}

    if ("LATE_DAY" not in state["setups_used_today"] and now >= late_start
            and (bar["close"] / day_open - 1.0) >= champion["late_day_momentum_threshold"]
            and bar["close"] > v):
        stop = min(v, bar["close"] * 0.995)
        frac, _ = _position_fraction(bar["close"], stop)
        if frac > 0:
            return {"action": "enter", "setup": "LATE_DAY", "price": bar["close"], "stop": stop, "size": frac}

    return {"action": "none"}


def _poll_once(ticker, champion):
    now = _now_ny()
    open_t, close_t = _session_bounds(now)
    today_str = now.date().isoformat()

    state = _load_state()
    if state.get("date") != today_str:
        state = {"date": today_str, "position": None, "setups_used_today": [],
                  "halted": state.get("halted", False), "peak_equity": state.get("peak_equity"),
                  "halt_start_ordinal": state.get("halt_start_ordinal")}

    equity, last_equity, positions = get_equity_and_positions()
    halt = DrawdownHalt(limit=DRAWDOWN_GUARD, resume_after_days=5)
    halt.peak = state["peak_equity"] or equity
    halt.halted = state["halted"]
    halt.halt_start_i = state["halt_start_ordinal"]
    drawdown = halt.update(equity, now.toordinal())
    day_ret = (equity / last_equity - 1.0) if last_equity else 0.0
    entries_allowed = (not halt.halted and day_ret > DAILY_LOSS_LIMIT
                       and not kill_switch_engaged("DAY"))

    bars = fetch_intraday_bars(ticker, start=open_t.astimezone(ZoneInfo("UTC")), minutes=1)
    if bars.empty:
        print(f"[{now:%H:%M:%S}] no bars yet.")
    else:
        bars = bars.droplevel(0) if bars.index.nlevels > 1 else bars
        bars.index = pd.to_datetime(bars.index).tz_convert(NY)
        latest_ts = bars.index[-1]
        if (now - latest_ts).total_seconds() > STALE_MINUTES * 60:
            print(f"[{now:%H:%M:%S}] STALE DATA (latest bar {latest_ts:%H:%M}) - skipping this poll.")
        else:
            decision = _decide(bars, state, now, champion, entries_allowed, ticker)
            if decision["action"] == "enter":
                qty = int((decision["size"] * equity) // decision["price"])
                if qty > 0:
                    order = submit_market_order(ticker, qty, "buy", label="DAY")
                    state["position"] = {"setup": decision["setup"], "entry_price": decision["price"],
                                          "stop": decision["stop"], "size": decision["size"], "qty": qty,
                                          "initial_risk": abs(decision["price"] - decision["stop"]) / decision["price"]}
                    state["setups_used_today"].append(decision["setup"])
                    _log_order({"time": now.isoformat(), "symbol": ticker, "side": "buy", "qty": qty,
                                "setup": decision["setup"], "order_id": str(order.id)})
                    print(f"[{now:%H:%M:%S}] ENTER {decision['setup']}: {qty} shares @ ~{decision['price']:.2f}, "
                          f"stop {decision['stop']:.2f}")
            elif decision["action"] == "exit":
                pos = decision["position"]
                qty = positions.get(ticker, pos.get("qty", 0))
                if qty > 0:
                    order = submit_market_order(ticker, qty, "sell", label="DAY")
                    _log_order({"time": now.isoformat(), "symbol": ticker, "side": "sell", "qty": qty,
                                "setup": pos["setup"], "reason": decision["reason"], "order_id": str(order.id)})
                    print(f"[{now:%H:%M:%S}] EXIT {pos['setup']} ({decision['reason']}): sold {qty} @ ~{decision['price']:.2f}")
                state["position"] = None

    state["peak_equity"] = halt.peak
    state["halted"] = halt.halted
    state["halt_start_ordinal"] = halt.halt_start_i
    _save_state(state)
    return now >= close_t


def main():
    print("=" * 70)
    print("DAY ENGINE - LIVE (PAPER) RUN")
    print("=" * 70)
    try:
        account = assert_paper_account()
    except AlpacaNotConfigured as e:
        print(f"NOT CONFIGURED: {e}")
        return
    print(f"Alpaca paper account {account.account_number}: equity ${float(account.equity):,.2f}")

    if kill_switch_engaged("DAY"):
        print("KILL SWITCH ENGAGED (reports/day/KILL_SWITCH exists) - exiting without trading.")
        return

    champion = {k: v for k, v in load_champion(CHAMPION_PATH, DEFAULT_PARAMS).items()
                if not k.startswith("_")}
    ticker = DAY_UNIVERSE[0]
    print(f"Ticker: {ticker} | champion params: {champion}")
    print(f"Polling every {POLL_SECONDS}s until the session cutoff. Ctrl+C to stop early "
          f"(any open position stays open at Alpaca - this script does not flatten on exit).")

    while True:
        now = _now_ny()
        open_t, close_t = _session_bounds(now)
        if now < open_t:
            wait = (open_t - now).total_seconds()
            print(f"Market not open yet - waiting {wait/60:.1f} min.")
            time.sleep(min(wait, POLL_SECONDS))
            continue
        done = _poll_once(ticker, champion)
        if done:
            print("Session cutoff reached. Done for today.")
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
