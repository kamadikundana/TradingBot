# Trading Bot — two engines, backtest + Alpaca paper trading

Two separate trading engines, as specified: a **DAILY** engine (holds days to
weeks) and a **DAY** engine (closes everything out before the session ends).
They never share positions, money, or logs — every order either engine
produces is labeled `DAILY` or `DAY`. Both can backtest (free historical
data) and both can place real paper orders at Alpaca (real market data,
zero real money). Neither has a code path to live trading.

```
src/
  common/            shared risk rules, kill switch, approval gates, regime detection, dashboard,
                     champion/challenger learning machinery (learner.py), the Alpaca client
                     (alpaca_client.py - paper-only, the only file that talks to Alpaca)
  daily/             the DAILY engine: backtest (run.py), learning loop (learn.py),
                     live paper trading (live.py)
  day/               the DAY engine: backtest (run.py), learning loop (learn.py),
                     live paper trading (live.py)
data/                cached price data (gitignored-style; re-downloadable)
reports/
  daily/             DAILY engine's output: backtest logs, tuning grids, champion_params.json,
                     experiment_log.csv, live_state.json, live_orders.csv
  day/               DAY engine's output: same pattern as daily/
  dashboard.html     generated dashboard - open it in a browser
.env.example         copy to .env and fill in your Alpaca PAPER keys (never committed, never
                     printed - see "Live paper trading" below)
```

## Status, honestly

| | Built | Backtested | Beats the bar you set | Approved to go live |
|---|---|---|---|---|
| **DAILY** (ETFs) | Yes | Yes, 22yrs + untouched 2yr holdout | No (Sharpe) | No — no paper-trading track record yet |
| **DAY** (SPY, prototype) | Yes | Yes, but only ~60 days of free data | No (profit factor 1.16, needs 1.2) | No — nowhere near enough data or trades |
| Dashboard | Yes, local HTML | — | — | — |
| Learning loop (champion/challenger) | Yes, both engines | — | — | — |
| Claude in the loop | This chat session | — | — | — |
| Gmail summaries | **Not built** | — | — | — |
| Stocks/futures/forex/crypto beyond SPY/ETFs | **Not built** | — | — | — |
| XGBoost vs. simple rules | **Not built** | — | — | — |
| Alpaca paper trading | Yes, both engines | — | — | Paper only, by design |

Neither engine is approved to go live with real money (that gate is
separate from, and unaffected by, the Alpaca paper-trading integration
above — paper trading is not "real money," and this project has no code
path to a live account regardless of approval status).

## Shared risk module (`src/common/risk.py`)

Both engines import the same rules, so a risk number can't drift between
them by accident:

- **Stop on every trade** — DAILY uses a 2.5x ATR(14) stop fixed at entry;
  DAY uses the opposite side of whatever setup triggered (opening range,
  VWAP, etc.), also fixed at entry.
- **Daily-loss brake**: a day down 2% or worse blocks new buys/entries.
- **Drawdown halt, "until you restart it"**: 12% for DAILY, 8% for DAY (your
  suggested starting points). A backtest has no operator to click restart —
  see each engine's own report for how that's modeled.
- **No leverage, no shorting** — both engines are long-only, capped at 100%
  of capital.
- **Kill switch**: drop a file named `KILL_SWITCH` in `reports/daily/` or
  `reports/day/` and that engine's `run.py` will refuse new orders until you
  delete it. Crude, but it works without touching code, and nothing but you
  (or me, when you ask) creates or removes that file.
- **Approval gate**: `approval_gate_check()` checks a run's metrics against
  your table (profitable, drawdown limit, risk-per-trade limit, paper-trading
  duration/trade count, DAILY's "beats buy-and-hold risk-adjusted," DAY's
  profit factor) and returns pass/fail per line, never a silent pass.

None of this is tunable by the backtest code itself — the numbers above are
constants you'd change by editing `src/common/risk.py`, not something either
engine adjusts on its own.

## Market-condition detection (`src/common/regime.py`)

Simple rules, not a model, per your "XGBoost only if it beats simple rules"
requirement: a day/asset is **volatile** if its realized vol is in the top
20% of its own trailing year; **trending** if not volatile and price is
>3% from its moving average; otherwise **sideways**. Used for reporting in
both engines; not yet wired into either engine's trade decisions beyond the
DAILY engine's existing 200-day trend filter, which does the same job for
that specific rule.

## DAILY engine — see `src/daily/README.md` for the full write-up

Momentum rotation across 10 liquid ETFs, 200-day trend filter, inverse-vol
position sizing, ATR stop loss, tuned across three rounds on development
data only, tested on an untouched 2-year holdout.

```powershell
python -m src.daily.run
```

**Bottom line**: Sharpe 0.77 on the holdout, drawdown -7.1% (comfortably
under the 12% limit) — but it still doesn't beat buy-and-hold's risk-adjusted
return, so the approval-gate check correctly says **NOT approved**. No
paper-trading track record exists yet either way.

### Learning loop — `src/daily/learn.py`

```powershell
python -m src.daily.learn
```

This is what "the bot learns from its trades" means here, concretely: it
reads the current champion parameters (`reports/daily/champion_params.json`),
tries a handful of small variations around them (momentum lookback, skip
days, trend-filter length — at most 6 per run), scores every one of them
**on development data only**, and promotes a challenger only if it clearly
beats the champion's Sharpe (by ≥0.01) without breaching the 12% drawdown
guard. Every attempt — promoted or not — is logged to
`reports/daily/experiment_log.csv`, and every promotion backs up the
previous champion (`champion_params_<timestamp>.json`) so it can always be
restored. `src.daily.run` always uses whatever the current champion is, so
a promotion here actually changes what the next report shows.

**What this is not**: it is not a machine-learning model, and it does not
learn continuously or in real time — it's a bounded, logged parameter
search you run occasionally (monthly, say), the same kind of change made by
hand earlier in this project, just automated and capped. Two honest limits
worth sitting with:
- **It can only improve development-period Sharpe — never the holdout.**
  The holdout is checked separately, afterward, by `src.daily.run`. Running
  the learner repeatedly and always re-peeking at the holdout would make
  the holdout meaningless; this design deliberately keeps them separate.
- **Dev improvement doesn't reliably transfer.** Across three real learner
  runs during development, development Sharpe climbed every time (0.77 →
  0.79 → 0.83) while holdout Sharpe moved around without a clear trend
  (0.80 → 0.73 → 0.77). That's the honest risk with any dev-only search:
  it can find real structure, or it can just fit noise in the development
  window — and from the holdout numbers alone, you can't fully tell which.
  That's exactly why the guard, the small cap, and the untouched holdout
  all exist: to limit the damage if it's the latter.

## DAY engine — prototype, run but not yet usable

Three long-only intraday setups on SPY 5-minute bars: opening-range
breakout, VWAP pullback, late-day momentum. One position at a time, flat
before the close every session.

```powershell
python -m src.day.run
```

**Bottom line, from `reports/day/last_run_output.txt`**: two rounds of
diagnosed fixes (see `src/day/strategies.py` header for the full log,
including a tried-and-rejected idea) took this sample from losing money to
**+0.95% total return, profit factor 1.16** (needs 1.2 — close, not there).
Notably, one plausible-sounding fix (an early "time stop" on opening-range
trades that looked like they'd failed) made things *worse* when tested and
was reverted — a reminder that intuition about what should help isn't
enough here, even on one small sample. The approval-gate check still fails
on the things that were never going to pass with 60 days of data anyway:
only 2.9 of the required 3 paper-trading months, 48 of the required 200
trades. Two rounds of fixes on one 60-day sample is a direction, not proof
it generalizes — there still isn't enough data here for a real dev/holdout
split.

**Why it's stuck at ~60 days**: free data (`yfinance`) only gives about 60
days of 5-minute bars and ~7 days of 1-minute bars for equities/ETFs. There
is no dev/holdout split here because there isn't enough data to split — any
parameter choice right now would just be curve-fit to two months. Getting
this engine to a real test needs one of:
- a paid intraday data vendor (years of minute bars), or
- an actual paper-trading broker feed (e.g., Alpaca, Interactive Brokers),
  run forward in real time for the 3 months your gate asks for.

That's a decision (and likely a cost) that's yours to make, not something I
should pick silently.

### Learning loop — `src/day/learn.py`

```powershell
python -m src.day.learn
```

Same champion/challenger mechanics as DAILY's (`reports/day/champion_params.json`,
`reports/day/experiment_log.csv`, automatic backups on promotion), scored on
profit factor instead of Sharpe. The honest difference: **there is no
holdout here at all** — with only 60 days of data, a promotion is evidence
from the one sample we have, not out-of-sample evidence like DAILY's. The
learner's own output says this every time it runs, deliberately, so it's
never mistaken for something stronger than it is.

## Live paper trading (Alpaca) — see "Live paper trading" section below

Both engines can now place real paper orders at Alpaca. Real money is never
involved — see that section for setup, how it works, and its limits.

## What this does NOT do

- **No real (live) trading, ever.** Paper trading at Alpaca is built and
  working (see below); nothing in this repo has a code path to a real
  brokerage account, and I won't add one.
- **No Claude-in-the-loop automation outside this chat.** You asked for
  start/stop/enable-market/report instructions and me reporting back — that
  is this conversation. There's no separate always-on script; if you want
  one, it needs an Anthropic API key and a decision about where it runs.
- **No Gmail integration.** Needs your OAuth consent, which isn't something
  I'll set up without you present for it.
- **No other markets yet.** Stocks, futures, forex, crypto are "added one
  at a time" per your spec; each needs its own data-source decision like the
  DAY engine above.
- **No XGBoost.** Per your spec it only earns a place if it beats these
  simple rules — there's nothing to compare it against yet in the DAY
  engine, and the DAILY engine's rules already have a 22-year track record
  to beat.

## Live paper trading (Alpaca)

Both engines can fetch live market data from Alpaca and manage real paper
orders and positions — Python owns all of this; it runs without me in the
loop. My role is to read what Python produces afterward and analyze it,
not to place or approve any trade.

### Setup (you do this part)

1. Create free Alpaca paper-trading API keys at
   `https://app.alpaca.markets/paper/dashboard/overview` (sign up / sign in
   is yours to do — not something I do on your behalf).
2. Copy `.env.example` to `.env` in the project root and fill in
   `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` with those paper keys. `.env` is
   git-ignored and never read back to you in chat.
3. `pip install -r requirements.txt` (adds `alpaca-py`, `python-dotenv`).

### Running it

```powershell
python -m src.daily.live   # run once per day, any time before the next open
python -m src.day.live     # run once each morning; it loops until the session cutoff
```

`src/common/alpaca_client.py` is the only file that talks to Alpaca, and it
refuses to run against anything but a paper account — checked via the
account number Alpaca itself reports (paper account numbers start with
"PA"), not just by trusting the keys you gave it. Every order is tagged
`DAILY` or `DAY` in its `client_order_id`, visible in Alpaca's own UI.

**What's reused vs. new**: live execution reuses the exact same decision
functions the backtests use — `compute_signals`/`compute_atr` for DAILY,
`_vwap`/`_position_fraction` and the same setup constants for DAY — nothing
about *what* the bot decides changed. What's new is everything a backtest
doesn't need: fetching live bars, checking the kill switch, the daily-loss
brake and drawdown halt (same limits, now checked against your live Alpaca
equity instead of a backtest NAV), stale-data protection (refuses to trade
on an old bar), and duplicate-order protection (re-running `src.daily.live`
the same day only re-checks stop-losses, it doesn't re-rebalance).

**Risk state persists** in `reports/daily/live_state.json` and
`reports/day/live_state.json` (peak equity, halted flag, open positions'
stops) — so the drawdown halt and per-position stops survive between runs,
same as they would in the backtest.

**Kill switch**: same mechanism as the backtest — drop a file named
`KILL_SWITCH` in `reports/daily/` or `reports/day/` and that engine refuses
all new orders, immediately, no code change needed.

### Claude's role — analysis only, by reading what Python wrote

Python places every order and enforces every risk rule; I never call
Alpaca and never place a trade. After you've run either engine live for a
while, ask me to review `reports/daily/live_orders.csv`,
`reports/day/live_orders.csv`, and the `live_state.json` files — I'll read
them the same way I already read `experiment_log.csv` and the backtest
reports, diagnose what's working or not, and suggest changes (same
champion/challenger discipline as `src.daily.learn` / `src.day.learn`:
tested, logged, never applied silently). That's the whole integration —
no server, no API on my side, just files Python writes that I read when
you ask.

### Honest limits

- **Not yet scheduled.** You start each script yourself. If you want it
  running automatically every weekday, that likely means a Windows Task
  Scheduler entry — a system-settings change I'd want your explicit go-ahead
  for before setting up.
- **DAY's live loop is a single Python process you leave running** during
  market hours; closing the terminal stops it (any open paper position
  stays open at Alpaca, it just stops being managed until you restart it).
- **Market-hours logic is hardcoded** (9:30–16:00 America/New_York) — it
  doesn't know about market holidays, so don't run it on one.
- **Whole-share quantities for DAY, notional (dollar) orders for DAILY** —
  a reasonable choice for each engine's style, not a universal rule.

## Dashboard

A local HTML page showing both engines separately, per your spec — status
badge (approved/not), the full approval-gate checklist with pass/fail per
line, key metrics tables, an equity curve, and (for DAY) recent trades.

```powershell
python -m src.common.dashboard
```

Writes `reports/dashboard.html`. Open it directly in a browser (double-click
it, or drag it into a tab). It only reads each engine's existing report
CSVs, so it never re-runs a backtest — regenerate it after a new
`src.daily.run` / `src.day.run` to pick up fresh numbers. It needs an
internet connection for the equity-curve chart (loads Chart.js from a CDN);
everything else — the tables, approval-gate checks, trade log — works
offline.

## Running everything

```powershell
pip install -r requirements.txt
python -m src.daily.learn   # occasionally - see "Learning loop" above for why not every time
python -m src.daily.run
python -m src.day.learn
python -m src.day.run
python -m src.common.dashboard
```
