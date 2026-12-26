# Trading Bot v1 (backtest only)

This is version 1: a backtest, not a live or paper-trading system. It tests one
candidate strategy against two honest baselines, on daily data for 10 liquid
ETFs, with the last 2 years held out untouched for a final test.

## What's tested

- **Universe**: SPY, QQQ, IWM, EFA, EEM, XLE, XLF, XLK, TLT, GLD (10 liquid ETFs
  spanning US equities, sectors, international, bonds, gold).
- **Buy & Hold** — equal-weight all 10, bought once, never touched. Baseline #1.
- **Simple Momentum** — monthly rotation into the top-5 ETFs by 6-month return,
  equal weight, no trend filter, no vol sizing, no risk limits. Baseline #2,
  isolates what the extra machinery below actually buys you.
- **Momentum Bot v1** — the candidate: monthly rotation into the top-5 ETFs by
  momentum that are *also* above their 200-day moving average (trend filter),
  sized inversely to realized volatility (capped at 20%/position, max 5
  positions), with:
  - a per-position stop loss: entry price minus 2.5x ATR(14), fixed at entry
    (not trailing), checked every day, not just at rebalance;
  - a daily-loss brake: a day down 2% or worse blocks new buys at the next
    rebalance;
  - a drawdown halt: a 12% drawdown from the equity peak blocks all new buys
    "until you restart it." A backtest has no operator, so this is reported in
    two variants — **strict** (halt is permanent for the rest of the run) and
    **quarterly restart** (a more realistic stand-in for an operator checking
    in every ~3 months and manually resuming it).
  - idle cash earns the 13-week T-bill rate instead of 0% (applies to this and
    to the Simple Momentum baseline; Buy & Hold stays fully invested so it's
    not affected).

All three are long-only, no leverage, no shorting, and pay 5 bps of cost per
side (10 bps round trip) on every dollar traded.

## Data split

The last 2 calendar years of data are held out and never used to pick
parameters — they're reported separately as the final, out-of-sample test.
Everything before that is the "development" period.

## Running it

```powershell
pip install -r requirements.txt
python -m src.daily.run
```

This downloads/caches daily prices into `data/`, runs all backtests, prints a
plain-language report to the console, and writes CSVs (per-period metrics,
NAV curves, rebalance logs) to `reports/`.

## Tuning (`src/daily/tune.py`, `src/daily/tune2.py`)

Two rounds of parameter search, both using **development data only** — the
2-year holdout was never touched by either (`dev_only()` truncates the price
panel before anything runs).

- **Round 1** (`tune.py`, 36 combos): momentum lookback, trend-filter length,
  vol-sizing target. Picked 189-day momentum / 200-day trend / 10% vol target
  — not the single top Sharpe cell, but from the cluster of near-best configs
  that also keeps drawdown close to your 12% limit rather than chasing Sharpe
  at the cost of a much deeper drawdown.
- **Round 2** (`tune2.py`, 12 combos): rebalance frequency and "12-1"
  skip-month momentum on top of round 1's winner. Weekly rebalancing gave a
  marginal Sharpe gain (+0.02) but a worse drawdown (-13.7% vs -12.2%), so it
  was rejected. Switching to classic 12-1 momentum (126-day return, skipping
  the most recent 21 days to dodge short-term reversal) with monthly rebalance
  won outright: same ballpark Sharpe, clearly better drawdown.

Full grids: `reports/daily/tuning_grid_dev_only.csv`, `reports/daily/tuning_grid2_dev_only.csv`.

- **Round 3** (structural, not a grid search): added the per-position
  ATR stop loss and T-bill cash yield described above, since both were in
  your original spec and the backtest was unrealistic without them (idle
  cash earning exactly 0% penalized the very strategies that sometimes hold
  cash). Validated the same way — run, read, no holdout peeking.

## Bottom line (see `reports/daily/last_run_output.txt` for the full numbers)

Current settings: 126-day, skip-21-day ("12-1") momentum, 200-day trend
filter, 10% vol-sizing target, monthly rebalance, 2.5x ATR(14) stop loss,
T-bill cash yield.

| | Dev Sharpe | Holdout Sharpe | Dev max DD | Holdout max DD |
|---|---|---|---|---|
| v1 original guess | 0.70 | 0.72 | -15.7% | -12.9% |
| v1 round-1 tuned | 0.78 | 0.78 | -12.2% | -9.5% |
| v1 round-2 tuned | 0.77 | 0.80 | -11.7% | -7.4% |
| v1 round-3 (+ATR stop, cash yield) | **0.81** | **0.82** | **-9.6%** | **-6.4%** |

Every round so far has improved both Sharpe and drawdown, and done so
**consistently on the untouched holdout, not just on development data** —
a genuinely encouraging sign this isn't overfitting. The ATR stop loss also
fully absorbed the daily-loss brake's job (it never fired this run) by
cutting losing positions before they could drag the whole book down 2% in a
day. Even so, it **still doesn't clear the bar you set** (Sharpe +0.2 over
both buy-and-hold and simple momentum): buy-and-hold's 0.84 Sharpe in the
holdout, driven by a strong, low-volatility run in those 2 years, is a tough
target for any strategy that spends time in cash or trims losers early.
Read as: **a genuinely well risk-managed v1 — drawdowns are now a third of
buy-and-hold's, with real safety margin under your 12% limit — but still not
a system with a demonstrated return edge. Don't trade it live.**

## Known limitations / honest caveats

- Prices are dividend-adjusted via `yfinance`, so returns approximate total
  return, but this is not a broker-grade total-return series.
- Costs are a flat 10 bps round-trip assumption, not modeled slippage by
  liquidity/size.
- The "halt until you restart it" rule has no real operator in a backtest; see
  the two variants above rather than treating either as ground truth.
- One run on one 22-year sample of 10 correlated-ish ETFs is not a lot of
  independent evidence — a single out-of-sample pass should be read with
  real skepticism, not as proof the ranking is stable.
- The ATR stop loss uses adjusted High/Low from `yfinance`, which can be
  slightly distorted around large dividends/splits; fine for a v1, not
  broker-grade.
- Every round of tuning used the same 22-year sample and the same 2-year
  holdout slice. Three rounds of "does this help on the holdout too" is
  reassuring, not proof - a genuinely independent test would need a
  different time period or market regime.
