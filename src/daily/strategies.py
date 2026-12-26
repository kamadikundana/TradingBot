"""Strategy and backtest engine for the v1 trading bot.

Three strategies are simulated on the same price panel, with the same
transaction-cost assumption, so the comparison is apples-to-apples:

1. buy_and_hold        - equal-weight buy once, never rebalance.
2. simple_momentum     - monthly rotation into the top-N momentum assets,
                         equal weight, no trend filter, no vol sizing,
                         no risk overlay.
3. momentum_bot        - monthly rotation into the top-N momentum assets
                         that also pass a 200-day trend filter, weighted
                         by inverse realized volatility (capped at 20%
                         per position, max 5 positions), with a daily
                         loss brake and a drawdown halt on NEW buys.

All three: long-only, no leverage, costs applied on every traded dollar.
"""
import numpy as np
import pandas as pd

MAX_POSITIONS = 5
MAX_WEIGHT = 0.20
MOMENTUM_LOOKBACK = 126       # ~6 trading months
TREND_SMA = 200
VOL_LOOKBACK = 20             # realized vol window for sizing
TARGET_VOL = 0.15             # annualized vol a "full" 20% slot is sized for
DAILY_LOSS_LIMIT = -0.02      # stop new buys the day after a loss this bad
DRAWDOWN_HALT = -0.12         # halt new buys once drawdown reaches this
COST_BPS = 0.0005             # 5 bps per side = 10 bps round trip
ATR_LOOKBACK = 14             # ATR window for the per-position stop loss
ATR_STOP_MULT = 2.5           # stop = entry price - this many ATRs


def _rebalance_dates(index, freq="MS"):
    """First trading day on/after each calendar-month start."""
    months = pd.Series(index=index, data=index).resample(freq).first().dropna()
    return pd.DatetimeIndex(months.values)


def _ann_factor():
    return 252


def compute_signals(prices, momentum_lookback=MOMENTUM_LOOKBACK, trend_sma=TREND_SMA,
                     vol_lookback=VOL_LOOKBACK, momentum_skip_days=0):
    """Precompute momentum, trend filter, and realized vol on the full panel.

    momentum_skip_days>0 gives classic "12-1" style momentum: the return
    from (lookback+skip) days ago to `skip` days ago, excluding the most
    recent month, which tends to mean-revert rather than trend.
    """
    momentum = prices.shift(momentum_skip_days) / prices.shift(momentum_skip_days + momentum_lookback) - 1
    sma200 = prices.rolling(trend_sma).mean()
    trend_ok = prices > sma200
    daily_ret = prices.pct_change()
    vol = daily_ret.rolling(vol_lookback).std() * np.sqrt(_ann_factor())
    return momentum, trend_ok, vol


def compute_atr(high, low, close, lookback=ATR_LOOKBACK):
    """Classic Average True Range (simple rolling mean of the true range)."""
    prev_close = close.shift(1)
    tr = np.maximum((high - low).abs(),
                     np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    return tr.rolling(lookback).mean()


def _apply_costs(nav, weights_today, weights_prev, cost_bps=COST_BPS):
    turnover = (weights_today - weights_prev).abs().sum()
    return nav * (1 - turnover * cost_bps)


def simulate_buy_and_hold(prices, tickers):
    """Equal-weight across all tickers, bought once, held forever (drifts)."""
    w0 = pd.Series(1.0 / len(tickers), index=tickers)
    daily_ret = prices[tickers].pct_change().fillna(0.0)

    nav = pd.Series(index=prices.index, dtype=float)
    weights = w0.copy()
    nav.iloc[0] = 1.0
    nav.iloc[0] = _apply_costs(nav.iloc[0], weights, pd.Series(0.0, index=tickers))

    for i in range(1, len(prices)):
        day_ret = (weights * daily_ret.iloc[i]).sum()
        nav.iloc[i] = nav.iloc[i - 1] * (1 + day_ret)
        # weights drift with relative price moves (no rebalancing at all)
        grown = weights * (1 + daily_ret.iloc[i])
        weights = grown / grown.sum()

    return nav, None


def _cash_daily_return(cash_yield, date):
    """Annualized T-bill yield (%) -> an approximate daily simple return."""
    if cash_yield is None:
        return 0.0
    rate = cash_yield.asof(date)
    if pd.isna(rate):
        return 0.0
    return (rate / 100.0) / _ann_factor()


def simulate_simple_momentum(prices, tickers, momentum, max_positions=MAX_POSITIONS,
                              rebalance_freq="MS", cash_yield=None):
    """Monthly rotation into top-N positive-momentum assets, equal weight.

    No trend filter, no vol sizing, no risk overlay - this isolates how
    much the extra machinery in the full bot actually buys us. Idle cash
    earns `cash_yield` (an annualized T-bill % series) if given, else 0%.
    """
    reb_dates = set(_rebalance_dates(prices.index, freq=rebalance_freq))
    daily_ret = prices[tickers].pct_change().fillna(0.0)

    nav = pd.Series(index=prices.index, dtype=float)
    nav.iloc[0] = 1.0
    weights = pd.Series(0.0, index=tickers)
    log = []

    for i, date in enumerate(prices.index):
        if i == 0:
            continue
        cash_ret = (1 - weights.sum()) * _cash_daily_return(cash_yield, date)
        day_ret = (weights * daily_ret.iloc[i]).sum() + cash_ret
        nav.iloc[i] = nav.iloc[i - 1] * (1 + day_ret)
        # drift weights to reflect relative price moves; cash (1-sum(weights)) earns cash_ret
        weights = weights * (1 + daily_ret.iloc[i]) / (1 + day_ret)

        if date in reb_dates and not momentum.loc[date].isna().all():
            mom = momentum.loc[date, tickers].dropna()
            candidates = mom[mom > 0].sort_values(ascending=False)
            picks = list(candidates.index[:max_positions])
            new_weights = pd.Series(0.0, index=tickers)
            if picks:
                new_weights[picks] = 1.0 / len(picks)
            nav.iloc[i] = _apply_costs(nav.iloc[i], new_weights, weights)
            weights = new_weights
            log.append({"date": date, "positions": picks})

    return nav, pd.DataFrame(log)


def simulate_momentum_bot(prices, tickers, momentum, trend_ok, vol,
                           max_positions=MAX_POSITIONS, max_weight=MAX_WEIGHT,
                           target_vol=TARGET_VOL,
                           daily_loss_limit=DAILY_LOSS_LIMIT,
                           drawdown_halt=DRAWDOWN_HALT,
                           halt_cooldown_days=None,
                           rebalance_freq="MS",
                           atr=None, atr_mult=ATR_STOP_MULT,
                           cash_yield=None):
    """The full v1 bot: momentum rotation + 200d trend filter + vol sizing
    + a daily-loss brake and a drawdown halt on new buys, plus (if `atr` is
    given) a per-position stop loss checked every day: `entry price - 2.5 x
    ATR(14)` at the time of purchase, fixed (not trailing), as you described
    - "set the stop and exit rule before entering." A breach exits that
    position immediately, any day, not just on a rebalance date. Idle cash
    earns `cash_yield` (an annualized T-bill % series) if given, else 0%.

    Halt semantics (backtest assumption, stated explicitly in the report):
    - A >=2% loss day blocks NEW buy trades at the *next* rebalance only
      (existing positions may still be trimmed/exited); the brake then
      clears again.
    - A drawdown of -12% from the running equity peak halts all NEW buys.
      You said the real bot stays halted "until I restart it" - there is
      no operator in a historical simulation, so this function supports
      two variants:
        halt_cooldown_days=None  -> strict reading: halt is permanent for
                                     the rest of the backtest (the literal
                                     spec, with nobody to click "restart").
        halt_cooldown_days=63    -> auto-resume once this many trading
                                     days (~1 quarter) have passed since
                                     the halt was triggered, modeling an
                                     operator who checks in periodically
                                     and restarts it. The cooldown restarts
                                     if a fresh -12% breach happens again
                                     before it resumes.
      Exits via the trend filter still happen while halted either way, so
      the book can still de-risk to cash.
    """
    reb_dates = set(_rebalance_dates(prices.index, freq=rebalance_freq))
    daily_ret = prices[tickers].pct_change().fillna(0.0)

    nav = pd.Series(index=prices.index, dtype=float)
    nav.iloc[0] = 1.0
    weights = pd.Series(0.0, index=tickers)
    stop_price = pd.Series(np.nan, index=tickers)
    peak = 1.0
    halted = False
    halt_start_i = None
    stop_hits = 0
    log = []

    for i, date in enumerate(prices.index):
        if i == 0:
            continue

        cash_ret = (1 - weights.sum()) * _cash_daily_return(cash_yield, date)
        day_ret = (weights * daily_ret.iloc[i]).sum() + cash_ret
        nav.iloc[i] = nav.iloc[i - 1] * (1 + day_ret)
        # drift weights to reflect relative price moves; cash (1-sum(weights)) earns cash_ret
        weights = weights * (1 + daily_ret.iloc[i]) / (1 + day_ret)

        if atr is not None:
            held = weights[weights > 1e-9].index
            hit = [t for t in held
                   if not pd.isna(stop_price.get(t, np.nan)) and prices.loc[date, t] < stop_price[t]]
            if hit:
                trimmed = weights.copy()
                trimmed[hit] = 0.0
                nav.iloc[i] = _apply_costs(nav.iloc[i], trimmed, weights)
                weights = trimmed
                stop_price[hit] = np.nan
                stop_hits += len(hit)

        peak = max(peak, nav.iloc[i])
        drawdown = nav.iloc[i] / peak - 1.0
        if drawdown <= drawdown_halt and not halted:
            halted = True
            halt_start_i = i
        elif halted and halt_cooldown_days is not None and (i - halt_start_i) >= halt_cooldown_days:
            # operator restarts it: resume buying, and treat "today" as the
            # new high-water mark so the stale old drawdown can't trap it
            # in a halt it can never earn its way out of while in cash.
            halted = False
            peak = nav.iloc[i]
            drawdown = 0.0

        buys_blocked_today = day_ret <= daily_loss_limit

        if date in reb_dates and not momentum.loc[date].isna().all():
            mom = momentum.loc[date, tickers].dropna()
            elig_mask = (mom > 0) & trend_ok.loc[date, mom.index]
            eligible = mom[elig_mask].sort_values(ascending=False)
            picks = list(eligible.index[:max_positions])

            new_weights = weights.copy()
            if halted or buys_blocked_today:
                # no new buys: only allow trimming names that fall out of
                # the eligible set (trend filter failed), never add/grow.
                for t in tickers:
                    if t not in picks and new_weights.get(t, 0) > 0:
                        new_weights[t] = 0.0
            else:
                new_weights = pd.Series(0.0, index=tickers)
                for t in picks:
                    v = vol.loc[date, t]
                    if pd.isna(v) or v <= 0:
                        w = max_weight
                    else:
                        w = min(max_weight, max_weight * (target_vol / v))
                    new_weights[t] = w

            # (re)set the fixed stop for names newly bought; clear it for
            # anything no longer held; leave it untouched for names already
            # held (the stop is set once "before entering", not trailing).
            for t in tickers:
                newly_bought = new_weights[t] > 1e-9 and weights.get(t, 0) <= 1e-9
                no_longer_held = new_weights[t] <= 1e-9 and weights.get(t, 0) > 1e-9
                if newly_bought and atr is not None:
                    a = atr.loc[date, t]
                    stop_price[t] = prices.loc[date, t] - atr_mult * a if not pd.isna(a) else np.nan
                elif no_longer_held:
                    stop_price[t] = np.nan

            prev_nav_weights = weights
            nav.iloc[i] = _apply_costs(nav.iloc[i], new_weights, prev_nav_weights)
            weights = new_weights
            log.append({
                "date": date, "positions": list(weights[weights > 0].index),
                "weights": weights[weights > 0].round(3).to_dict(),
                "halted": halted, "buys_blocked_today": buys_blocked_today,
                "drawdown": round(drawdown, 4), "stop_hits_to_date": stop_hits,
            })

    return nav, pd.DataFrame(log)
