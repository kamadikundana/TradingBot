"""Alpaca paper-trading client - the ONLY place in this project that talks
to Alpaca. Both live executors (src/daily/live.py, src/day/live.py) go
through this module, so "paper only, never live" is enforced in one place
instead of trusted to every call site.

Credentials come from a local .env file (ALPACA_API_KEY, ALPACA_SECRET_KEY)
via python-dotenv - never hardcoded, never logged, never printed.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

_API_KEY = os.environ.get("ALPACA_API_KEY")
_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")


class AlpacaNotConfigured(RuntimeError):
    pass


def _require_keys():
    if not _API_KEY or not _SECRET_KEY:
        raise AlpacaNotConfigured(
            "ALPACA_API_KEY / ALPACA_SECRET_KEY not set. Copy .env.example to .env "
            "and fill in your Alpaca PAPER trading keys (never your live keys).")


def trading_client() -> TradingClient:
    """Always paper=True - this project has no code path to a live account."""
    _require_keys()
    return TradingClient(_API_KEY, _SECRET_KEY, paper=True)


def data_client() -> StockHistoricalDataClient:
    _require_keys()
    return StockHistoricalDataClient(_API_KEY, _SECRET_KEY)


def assert_paper_account():
    """Defense in depth: even if keys were somehow live keys, refuse to
    proceed unless Alpaca itself reports this account as a paper account."""
    client = trading_client()
    account = client.get_account()
    # Alpaca paper accounts' account numbers start with "PA"; this is the
    # documented way to tell paper and live accounts apart from the API.
    if not str(account.account_number).startswith("PA"):
        raise AlpacaNotConfigured(
            "This does not look like an Alpaca PAPER account (account_number "
            f"'{account.account_number}' doesn't start with 'PA'). Refusing to "
            "trade - this project only ever runs against paper accounts.")
    return account


def fetch_daily_bars(symbols, start, end=None):
    """Daily OHLCV bars for `symbols` from `start` to `end` (default: now)."""
    client = data_client()
    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
                            start=start, end=end)
    bars = client.get_stock_bars(req)
    return bars.df  # MultiIndex (symbol, timestamp) DataFrame


def fetch_intraday_bars(symbol, start, end=None, minutes=5):
    client = data_client()
    tf = TimeFrame.Minute if minutes == 1 else TimeFrame(minutes, TimeFrameUnit.Minute)
    req = StockBarsRequest(symbol_or_symbols=[symbol], timeframe=tf, start=start, end=end)
    bars = client.get_stock_bars(req)
    return bars.df


def get_equity_and_positions():
    client = trading_client()
    account = client.get_account()
    positions = {p.symbol: float(p.qty) for p in client.get_all_positions()}
    return float(account.equity), float(account.last_equity), positions


def submit_market_order(symbol, qty, side, label):
    """side: 'buy' or 'sell'. `label` (e.g. 'DAILY' or 'DAY') is recorded in
    client_order_id so every order placed by this project is traceable back
    to the engine that placed it, even by looking at Alpaca's own UI."""
    if qty <= 0:
        return None
    client = trading_client()
    order = MarketOrderRequest(
        symbol=symbol, qty=qty,
        side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
        time_in_force=TimeInForce.DAY,
        client_order_id=f"{label}-{symbol}-{side}",
    )
    return client.submit_order(order)
