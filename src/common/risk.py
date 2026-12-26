"""Risk rules shared by the DAILY and DAY engines.

Per your spec: a stop on every trade, a block on new buys after a 2%
daily loss, a halt at a drawdown limit until you restart it, no leverage,
no shorting, and a kill switch. These numbers are starting points, not
tuned - changing them is a decision for you, not something either engine
does on its own.
"""
from pathlib import Path
from dataclasses import dataclass, field

DAILY_LOSS_LIMIT = -0.02          # both engines: block new buys after a day down this much

# Approval-gate starting points per your table. "Daily" = holds days/weeks.
# "Day" = closes flat every session.
APPROVAL_GATES = {
    "DAILY": {
        "max_drawdown": -0.12,
        "risk_per_trade": 0.01,
        "min_paper_months": 6,
        "min_paper_trades": 0,     # not specified for Daily
        "must_beat_buy_and_hold_risk_adjusted": True,
        "must_be_profitable": True,
    },
    "DAY": {
        "max_drawdown": -0.08,
        "risk_per_trade": 0.005,
        "min_paper_months": 3,
        "min_paper_trades": 200,
        "min_profit_factor": 1.2,  # gains >= 1.2x losses
        "must_be_profitable": True,
    },
}

KILL_SWITCH_DIR = Path(__file__).resolve().parent.parent.parent / "reports"


def kill_switch_path(engine: str) -> Path:
    return KILL_SWITCH_DIR / engine.lower() / "KILL_SWITCH"


def kill_switch_engaged(engine: str) -> bool:
    """A file-based kill switch: drop a file named KILL_SWITCH in that
    engine's reports folder to block every new order, instantly, without
    touching any code. Remove the file to clear it."""
    return kill_switch_path(engine).exists()


def engage_kill_switch(engine: str, reason: str = ""):
    p = kill_switch_path(engine)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(reason or "manually engaged")


def clear_kill_switch(engine: str):
    p = kill_switch_path(engine)
    if p.exists():
        p.unlink()


@dataclass
class DrawdownHalt:
    """Halts new buys at `limit` drawdown from peak equity, until cleared.

    This is the backtest stand-in for "halt until I restart it" - there is
    no live operator in a backtest, so `resume_after_days` (if set) models
    an operator checking in periodically; left None, the halt is permanent
    for the rest of the run, matching the literal spec.
    """
    limit: float
    resume_after_days: int | None = None
    peak: float = 1.0
    halted: bool = False
    halt_start_i: int | None = None

    def update(self, nav: float, i: int) -> float:
        """Call once per day with the day's NAV. Returns current drawdown."""
        self.peak = max(self.peak, nav)
        drawdown = nav / self.peak - 1.0
        if drawdown <= self.limit and not self.halted:
            self.halted = True
            self.halt_start_i = i
        elif (self.halted and self.resume_after_days is not None
              and (i - self.halt_start_i) >= self.resume_after_days):
            self.halted = False
            self.peak = nav
            drawdown = 0.0
        return drawdown


def approval_gate_check(engine: str, metrics: dict, risk_per_trade: float | None = None,
                         paper_months: float = 0.0, paper_trades: int = 0) -> dict:
    """Checks backtest/paper-trading metrics against the approval-gate table.

    `metrics` needs: total_return, max_drawdown, and (for DAILY) sharpe plus
    a `benchmark_sharpe` to compare against; (for DAY) a `profit_factor`.
    Returns {"approved": bool, "checks": {name: (passed, detail)}}.
    """
    gate = APPROVAL_GATES[engine]
    checks = {}

    checks["profitable"] = (
        metrics.get("total_return", -1) > 0,
        f"total_return={metrics.get('total_return', float('nan')):+.1%}",
    )
    checks["max_drawdown"] = (
        metrics.get("max_drawdown", -1) >= gate["max_drawdown"],
        f"max_drawdown={metrics.get('max_drawdown', float('nan')):.1%} "
        f"(limit {gate['max_drawdown']:.0%})",
    )
    if risk_per_trade is not None:
        checks["risk_per_trade"] = (
            risk_per_trade <= gate["risk_per_trade"],
            f"risk_per_trade={risk_per_trade:.2%} (limit {gate['risk_per_trade']:.1%})",
        )
    checks["paper_trading_duration"] = (
        paper_months >= gate["min_paper_months"],
        f"paper_months={paper_months:.1f} (needs {gate['min_paper_months']})",
    )
    if engine == "DAY":
        checks["paper_trade_count"] = (
            paper_trades >= gate["min_paper_trades"],
            f"paper_trades={paper_trades} (needs {gate['min_paper_trades']})",
        )
        checks["profit_factor"] = (
            metrics.get("profit_factor", 0) >= gate["min_profit_factor"],
            f"profit_factor={metrics.get('profit_factor', float('nan')):.2f} "
            f"(needs {gate['min_profit_factor']})",
        )
    if engine == "DAILY":
        checks["beats_benchmark_risk_adjusted"] = (
            metrics.get("sharpe", -99) - metrics.get("benchmark_sharpe", 99) > 0,
            f"sharpe={metrics.get('sharpe', float('nan')):.2f} vs "
            f"benchmark={metrics.get('benchmark_sharpe', float('nan')):.2f}",
        )

    approved = all(passed for passed, _ in checks.values())
    return {"approved": approved, "checks": checks}
