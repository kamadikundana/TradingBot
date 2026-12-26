"""DAY engine: three long-only intraday setups, flat before the close.

Opening-range breakout, VWAP pullback, and late-day momentum. No leverage,
no shorting (same rule as the DAILY engine), one position at a time, and
every position is closed out before the session cutoff - no overnight risk.
This is a backtest on ~60 days of free 5-minute bars (see src/day/data.py);
it is a proof of concept, not something that can clear your 3-month /
200-trade paper-trading gate yet.

Every change below is diagnosed from the trade log, not a blind parameter
sweep - there isn't enough data for a real dev/holdout split, so each is a
one-shot comparison against the previous version, not a validated tune.

Iteration 1:
- VWAP pullback's stop was only 0.15% below VWAP, which got clipped by
  ordinary intrabar noise on 16 of its 32 trades. Widened to 0.4% and added
  a bullish-reversal confirmation (this bar closes above the prior bar's
  high) so entries are real bounces, not just a drift across the line.
- Added a breakeven stop: once a trade is up 1x its own initial risk, the
  stop moves to entry, so a winner that reverses gives back less.
Result: total return -1.0% -> +0.9%, profit factor 0.87 -> 1.16.

Iteration 2:
- Diagnosed that the breakeven stop was *hurting* ORB specifically (its win
  rate dropped from 37% to 21%) - ORB is a trend-continuation setup that
  needs room to run, unlike VWAP pullback's quick bounce. Restricted
  breakeven to VWAP_PULLBACK/LATE_DAY only. Essentially neutral on net
  numbers (+0.95% / 1.16 profit factor, same as iteration 1) but a cleaner,
  more defensible rule set.
- Tried and REJECTED: an "ORB time stop" that cut trades still underwater
  30 minutes after entry, on the theory that a real breakout should show
  profit quickly. It made things worse (profit factor 1.16 -> 1.09, return
  +0.95% -> +0.58%) - most of those "underwater at 30 min" ORB trades were
  normal pullbacks that went on to recover by the close, not failures.
  Reverted. Recording this because a negative result is still a result: the
  instinct "cut it faster" was wrong here.
"""
import numpy as np
import pandas as pd

from src.common.risk import DAILY_LOSS_LIMIT, APPROVAL_GATES

OR_MINUTES = 30                 # opening-range window
LATE_DAY_MINUTES = 60           # "late day" window before the cutoff
CUTOFF_BUFFER_MINUTES = 5       # flatten this many minutes before session end
VWAP_PULLBACK_BUFFER = 0.004    # how close to VWAP counts as a "pullback" (widened from
                                 # 0.0015: the tight version stopped out 16 of 32 trades -
                                 # half - on ordinary intrabar noise, not real reversals)
LATE_DAY_MOMENTUM_THRESHOLD = 0.003   # day's move so far, to count as momentum
RISK_PER_TRADE = APPROVAL_GATES["DAY"]["risk_per_trade"]   # 0.5% of capital
COST_BPS = 0.0002                # 2 bps per side, tighter than daily (liquid ETF, intraday)
MAX_RISK_STOP_PCT = 0.02         # ignore degenerate/huge stops (bad data, gaps)
BREAKEVEN_AT_R = 1.0             # once a trade is up this many multiples of its own
                                  # initial risk, move its stop to breakeven
BREAKEVEN_SETUPS = {"VWAP_PULLBACK", "LATE_DAY"}  # NOT ORB - see iteration 2 note below


def _session_bars(bars: pd.DataFrame, date) -> pd.DataFrame:
    return bars[bars.index.date == date]


def _vwap(day_bars: pd.DataFrame) -> pd.Series:
    typical = (day_bars["high"] + day_bars["low"] + day_bars["close"]) / 3
    cum_vol = day_bars["volume"].cumsum().replace(0, np.nan)
    return (typical * day_bars["volume"]).cumsum() / cum_vol


def _position_fraction(entry, stop):
    stop_dist_pct = abs(entry - stop) / entry
    if stop_dist_pct <= 0 or stop_dist_pct > MAX_RISK_STOP_PCT:
        return 0.0, stop_dist_pct
    return min(1.0, RISK_PER_TRADE / stop_dist_pct), stop_dist_pct


def simulate_day(day_bars: pd.DataFrame, daily_loss_limit=DAILY_LOSS_LIMIT,
                  cost_bps=COST_BPS, entries_allowed=True,
                  vwap_pullback_buffer=VWAP_PULLBACK_BUFFER,
                  late_day_momentum_threshold=LATE_DAY_MOMENTUM_THRESHOLD,
                  breakeven_at_r=BREAKEVEN_AT_R, breakeven_setups=BREAKEVEN_SETUPS):
    """Simulate one session. Returns (day_return, list_of_trade_dicts).

    day_return is this session's P&L as a fraction of the capital this
    engine allocates to a single day (independent of other days - a bad
    day never risks more than its own sized trades).
    """
    if len(day_bars) < 5:
        return 0.0, []

    vwap = _vwap(day_bars)
    session_start = day_bars.index[0]
    session_end = day_bars.index[-1]
    cutoff = session_end - pd.Timedelta(minutes=CUTOFF_BUFFER_MINUTES)
    or_end = session_start + pd.Timedelta(minutes=OR_MINUTES)
    late_start = session_end - pd.Timedelta(minutes=LATE_DAY_MINUTES)

    or_bars = day_bars[day_bars.index < or_end]
    if or_bars.empty:
        return 0.0, []
    or_high, or_low = or_bars["high"].max(), or_bars["low"].min()
    day_open = day_bars["open"].iloc[0]

    trades = []
    day_pnl = 0.0
    position = None     # dict: entry_price, stop, size, setup, entry_time, initial_risk
    setups_used_today = set()
    blocked = False
    prev_bar = None

    for ts, bar in day_bars.iterrows():
        if ts < or_end:
            prev_bar = bar
            continue

        if position is not None:
            # once up >= BREAKEVEN_AT_R x its own initial risk, lock in breakeven
            gain = bar["high"] / position["entry_price"] - 1.0
            if position["setup"] in breakeven_setups and gain >= breakeven_at_r * position["initial_risk"]:
                position["stop"] = max(position["stop"], position["entry_price"])

            hit_stop = bar["low"] <= position["stop"]
            at_cutoff = ts >= cutoff
            if hit_stop or at_cutoff:
                exit_price, reason = (position["stop"], "stop") if hit_stop else (bar["close"], "cutoff")
                gross = exit_price / position["entry_price"] - 1.0
                net = gross * position["size"] - 2 * cost_bps * position["size"]
                day_pnl += net
                trades.append({**position, "exit_time": ts, "exit_price": exit_price,
                                "net_return": net, "exit_reason": reason})
                position = None
                blocked = blocked or (day_pnl <= daily_loss_limit)
            prev_bar = bar
            continue

        if blocked or ts >= cutoff or not entries_allowed:
            prev_bar = bar
            continue

        # 1) Opening-range breakout: first break above the OR high.
        if "ORB" not in setups_used_today and bar["close"] > or_high:
            frac, risk_pct = _position_fraction(bar["close"], or_low)
            if frac > 0:
                position = {"entry_time": ts, "entry_price": bar["close"],
                            "stop": or_low, "size": frac, "setup": "ORB",
                            "initial_risk": risk_pct}
                setups_used_today.add("ORB")
                prev_bar = bar
                continue

        # 2) VWAP pullback: in an established move above VWAP, price dips
        #    to near VWAP, and this bar is a bullish reversal (closes back
        #    above VWAP *and* above the prior bar's high - a real bounce,
        #    not just drifting sideways across the line).
        v = vwap.loc[ts]
        if ("VWAP_PULLBACK" not in setups_used_today and bar["close"] > day_open
                and bar["close"] > v
                and (bar["low"] - v) / v <= vwap_pullback_buffer
                and prev_bar is not None and bar["close"] > prev_bar["high"]):
            stop = v * (1 - vwap_pullback_buffer)
            frac, risk_pct = _position_fraction(bar["close"], stop)
            if frac > 0:
                position = {"entry_time": ts, "entry_price": bar["close"],
                            "stop": stop, "size": frac, "setup": "VWAP_PULLBACK",
                            "initial_risk": risk_pct}
                setups_used_today.add("VWAP_PULLBACK")
                prev_bar = bar
                continue

        # 3) Late-day momentum: in the last hour, if the day's move so far
        #    is a clear positive trend and still above VWAP, ride it home.
        if ("LATE_DAY" not in setups_used_today and ts >= late_start
                and (bar["close"] / day_open - 1.0) >= late_day_momentum_threshold
                and bar["close"] > v):
            stop = min(v, bar["close"] * (1 - MAX_RISK_STOP_PCT / 4))
            frac, risk_pct = _position_fraction(bar["close"], stop)
            if frac > 0:
                position = {"entry_time": ts, "entry_price": bar["close"],
                            "stop": stop, "size": frac, "setup": "LATE_DAY",
                            "initial_risk": risk_pct}
                setups_used_today.add("LATE_DAY")
        prev_bar = bar

    # force-flatten if still open at the very end (shouldn't happen given cutoff, but safe)
    if position is not None:
        last = day_bars.iloc[-1]
        gross = last["close"] / position["entry_price"] - 1.0
        net = gross * position["size"] - 2 * cost_bps * position["size"]
        day_pnl += net
        trades.append({**position, "exit_time": day_bars.index[-1], "exit_price": last["close"],
                        "net_return": net, "exit_reason": "forced_eod"})

    return day_pnl, trades
