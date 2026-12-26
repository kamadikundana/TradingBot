"""Builds a local HTML dashboard from each engine's own report CSVs.

Reads only files both engines already write under reports/<engine>/ - this
never re-runs a backtest, so the dashboard always matches whatever the last
`python -m src.daily.run` / `python -m src.day.run` actually produced.
Shows DAILY and DAY as two separate sections, per your spec, each with its
own approval-gate status, kill-switch state, and equity curve.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from src.common.risk import approval_gate_check, kill_switch_engaged, APPROVAL_GATES

REPORTS = Path(__file__).resolve().parent.parent.parent / "reports"


def _daily_section():
    d = REPORTS / "daily"
    if not (d / "holdout_period_metrics.csv").exists():
        return None

    holdout = pd.read_csv(d / "holdout_period_metrics.csv", index_col=0)
    dev = pd.read_csv(d / "development_period_metrics.csv", index_col=0)
    nav = pd.read_csv(d / "nav_curves.csv", index_col=0, parse_dates=True)
    regime = pd.read_csv(d / "regime_mix.csv", index_col=0)

    bot_key = "Momentum Bot v1 - halt w/ quarterly restart"
    bh_key = "Buy & Hold (equal-weight, all 10)"
    sm_key = "Simple Momentum (no filter/sizing)"

    gate_metrics = {
        "total_return": holdout.loc[bot_key, "total_return"],
        "max_drawdown": holdout.loc[bot_key, "max_drawdown"],
        "sharpe": holdout.loc[bot_key, "sharpe"],
        "benchmark_sharpe": holdout.loc[bh_key, "sharpe"],
    }
    gate = approval_gate_check("DAILY", gate_metrics, risk_per_trade=0.0056, paper_months=0.0)

    nav_sample = nav.iloc[::5]  # thin out 22 years of daily points for the browser
    chart = {
        "labels": nav_sample.index.strftime("%Y-%m-%d").tolist(),
        "series": {col: nav_sample[col].round(4).tolist() for col in nav.columns},
    }

    return {
        "engine": "DAILY",
        "universe": "10 ETFs: SPY, QQQ, IWM, EFA, EEM, XLE, XLF, XLK, TLT, GLD",
        "description": "Monthly momentum rotation, 200-day trend filter, "
                        "inverse-vol sizing, ATR stop, holds days to weeks.",
        "kill_switch": kill_switch_engaged("DAILY"),
        "approved": gate["approved"],
        "checks": [{"name": k, "passed": v[0], "detail": v[1]} for k, v in gate["checks"].items()],
        "metrics": {
            "holdout": holdout.round(4).to_dict(orient="index"),
            "development": dev.round(4).to_dict(orient="index"),
        },
        "regime": regime.round(1).to_dict(orient="index"),
        "chart": chart,
        "bot_key": bot_key,
    }


def _day_section():
    d = REPORTS / "day"
    nav_path = d / "SPY_nav.csv"
    if not nav_path.exists():
        return None

    nav = pd.read_csv(nav_path, parse_dates=["date"])
    trades = pd.read_csv(d / "SPY_trades.csv")

    n_days = len(nav)
    total_return = float(nav["nav"].iloc[-1] - 1.0) if n_days else 0.0
    max_dd = float(nav["drawdown"].min()) if n_days else 0.0
    n_trades = len(trades)
    wins = trades[trades["net_return"] > 0]["net_return"].sum() if n_trades else 0.0
    losses = -trades[trades["net_return"] < 0]["net_return"].sum() if n_trades else 0.0
    profit_factor = (wins / losses) if losses > 0 else (float("inf") if wins > 0 else 0.0)
    win_rate = float((trades["net_return"] > 0).mean()) if n_trades else 0.0

    gate = approval_gate_check(
        "DAY", {"total_return": total_return, "max_drawdown": max_dd, "profit_factor": profit_factor},
        risk_per_trade=APPROVAL_GATES["DAY"]["risk_per_trade"],
        paper_months=n_days / 21, paper_trades=n_trades,
    )

    chart = {
        "labels": nav["date"].dt.strftime("%Y-%m-%d").tolist(),
        "series": {"NAV": nav["nav"].round(4).tolist()},
    }

    setup_counts = trades["setup"].value_counts().to_dict() if n_trades else {}
    recent_trades = trades.tail(15)[
        ["date", "setup", "entry_price", "exit_price", "net_return", "exit_reason"]
    ].round(4).to_dict(orient="records") if n_trades else []

    return {
        "engine": "DAY",
        "universe": "SPY (prototype, 5-min bars, ~60 days of free data)",
        "description": "Opening-range breakout, VWAP pullback, late-day momentum. "
                        "Flat before every session close.",
        "kill_switch": kill_switch_engaged("DAY"),
        "approved": gate["approved"],
        "checks": [{"name": k, "passed": v[0], "detail": v[1]} for k, v in gate["checks"].items()],
        "stats": {
            "sessions": n_days, "trades": n_trades, "total_return": round(total_return, 4),
            "max_drawdown": round(max_dd, 4), "win_rate": round(win_rate, 4),
            "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else None,
            "setup_counts": setup_counts,
        },
        "chart": chart,
        "recent_trades": recent_trades,
    }


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Trading Bot Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root {{
    --bg: #0f1117; --panel: #171a23; --border: #2a2f3d; --text: #e6e8ee;
    --muted: #8b90a0; --pass: #3ddc84; --fail: #ff6b6b; --accent: #5b8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
          font-family: -apple-system, Segoe UI, Roboto, sans-serif; padding: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .sub {{ color: var(--muted); margin-bottom: 24px; font-size: 13px; }}
  .engine {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
             padding: 20px; margin-bottom: 24px; }}
  .engine-head {{ display:flex; align-items:center; gap:12px; flex-wrap: wrap; margin-bottom: 8px; }}
  .engine-head h2 {{ margin:0; font-size:17px; }}
  .badge {{ padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.approved {{ background: rgba(61,220,132,0.15); color: var(--pass); }}
  .badge.not-approved {{ background: rgba(255,107,107,0.15); color: var(--fail); }}
  .badge.kill {{ background: rgba(255,107,107,0.25); color: var(--fail); }}
  .desc {{ color: var(--muted); font-size: 13px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .checks {{ list-style: none; padding: 0; margin: 8px 0 0; font-size: 12.5px; }}
  .checks li {{ padding: 3px 0; display:flex; gap:8px; }}
  .tick {{ width: 16px; }}
  .pass {{ color: var(--pass); }} .fail {{ color: var(--fail); }}
  .chart-wrap {{ grid-column: 1 / -1; background: #11141c; border-radius: 8px; padding: 12px; }}
  canvas {{ max-height: 260px; }}
  .section-title {{ font-size: 12px; text-transform: uppercase; letter-spacing: .05em;
                     color: var(--muted); margin: 16px 0 6px; }}
  .generated {{ color: var(--muted); font-size: 11px; margin-top: 24px; }}
</style>
</head>
<body>
<h1>Trading Bot Dashboard</h1>
<div class="sub">Backtest only. Neither engine has placed a real order, paper or live.</div>
<div id="root"></div>
<div class="generated">Generated from reports/daily and reports/day. Regenerate with
<code>python -m src.common.dashboard</code> after a new backtest run.</div>
<script>
const DATA = __DATA_JSON__;
const COLORS = ["#5b8cff", "#3ddc84", "#ffb020", "#ff6b6b", "#c084fc"];

function fmtPct(x) {{ return x === null || x === undefined || isNaN(x) ? "–" : (x*100).toFixed(1) + "%"; }}
function fmtNum(x) {{ return x === null || x === undefined || isNaN(x) ? "–" : Number(x).toFixed(2); }}

function renderChecks(checks) {{
  return '<ul class="checks">' + checks.map(c =>
    `<li><span class="tick ${{c.passed ? 'pass':'fail'}}">${{c.passed ? '✓':'✗'}}</span>
     <span>${{c.name.replace(/_/g,' ')}}: ${{c.detail}}</span></li>`
  ).join('') + '</ul>';
}}

function metricsTable(rows) {{
  const cols = ["total_return","cagr","ann_vol","sharpe","max_drawdown","calmar"];
  let html = '<table><tr><th>Strategy</th>' + cols.map(c=>`<th>${{c}}</th>`).join('') + '</tr>';
  for (const [name, m] of Object.entries(rows)) {{
    html += '<tr><td>' + name + '</td>' + cols.map(c => {{
      const v = m[c];
      return '<td>' + (c.includes('drawdown') || c==='total_return' || c==='ann_vol' || c==='cagr'
        ? fmtPct(v) : fmtNum(v)) + '</td>';
    }}).join('') + '</tr>';
  }}
  return html + '</table>';
}}

function makeChart(canvasId, chartData) {{
  if (typeof Chart === 'undefined') {{
    document.getElementById(canvasId).replaceWith(
      Object.assign(document.createElement('div'), {{
        style: 'color:#8b90a0;font-size:12px;padding:8px;',
        textContent: 'Chart.js did not load (no internet access here) - open this file in a normal browser with a network connection to see the equity curve.',
      }})
    );
    return;
  }}
  const ctx = document.getElementById(canvasId).getContext('2d');
  new Chart(ctx, {{
    type: 'line',
    data: {{
      labels: chartData.labels,
      datasets: Object.entries(chartData.series).map(([name, vals], i) => ({{
        label: name, data: vals, borderColor: COLORS[i % COLORS.length],
        borderWidth: 1.5, pointRadius: 0, tension: 0.1,
      }})),
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{ legend: {{ labels: {{ color: '#e6e8ee', font: {{ size: 11 }} }} }} }},
      scales: {{
        x: {{ ticks: {{ color: '#8b90a0', maxTicksLimit: 10 }}, grid: {{ color: '#2a2f3d' }} }},
        y: {{ ticks: {{ color: '#8b90a0' }}, grid: {{ color: '#2a2f3d' }} }},
      }},
    }},
  }});
}}

let html = '';

if (DATA.daily) {{
  const e = DATA.daily;
  html += `
  <div class="engine">
    <div class="engine-head">
      <h2>DAILY engine</h2>
      <span class="badge ${{e.approved ? 'approved' : 'not-approved'}}">
        ${{e.approved ? 'APPROVED' : 'NOT APPROVED'}}</span>
      ${{e.kill_switch ? '<span class="badge kill">KILL SWITCH ENGAGED</span>' : ''}}
    </div>
    <div class="desc">${{e.universe}} — ${{e.description}}</div>
    <div class="grid">
      <div class="chart-wrap"><canvas id="dailyChart"></canvas></div>
      <div>
        <div class="section-title">Held-out test (never used to pick parameters)</div>
        ${{metricsTable(e.metrics.holdout)}}
      </div>
      <div>
        <div class="section-title">Approval-gate check</div>
        ${{renderChecks(e.checks)}}
      </div>
    </div>
  </div>`;
}}

if (DATA.day) {{
  const e = DATA.day;
  html += `
  <div class="engine">
    <div class="engine-head">
      <h2>DAY engine</h2>
      <span class="badge ${{e.approved ? 'approved' : 'not-approved'}}">
        ${{e.approved ? 'APPROVED' : 'NOT APPROVED'}}</span>
      ${{e.kill_switch ? '<span class="badge kill">KILL SWITCH ENGAGED</span>' : ''}}
    </div>
    <div class="desc">${{e.universe}} — ${{e.description}}</div>
    <div class="grid">
      <div class="chart-wrap"><canvas id="dayChart"></canvas></div>
      <div>
        <div class="section-title">Backtest summary (${{e.stats.sessions}} sessions, ${{e.stats.trades}} trades)</div>
        <table>
          <tr><td>Total return</td><td>${{fmtPct(e.stats.total_return)}}</td></tr>
          <tr><td>Max drawdown</td><td>${{fmtPct(e.stats.max_drawdown)}}</td></tr>
          <tr><td>Win rate</td><td>${{fmtPct(e.stats.win_rate)}}</td></tr>
          <tr><td>Profit factor</td><td>${{e.stats.profit_factor ?? '–'}}</td></tr>
          <tr><td>Trades by setup</td><td>${{Object.entries(e.stats.setup_counts).map(([k,v])=>k+': '+v).join(', ')}}</td></tr>
        </table>
      </div>
      <div>
        <div class="section-title">Approval-gate check</div>
        ${{renderChecks(e.checks)}}
      </div>
      <div>
        <div class="section-title">Recent trades</div>
        <table>
          <tr><th>Date</th><th>Setup</th><th>Entry</th><th>Exit</th><th>Return</th><th>Reason</th></tr>
          ${{e.recent_trades.map(t => `<tr>
            <td>${{t.date}}</td><td>${{t.setup}}</td><td>${{fmtNum(t.entry_price)}}</td>
            <td>${{fmtNum(t.exit_price)}}</td><td>${{fmtPct(t.net_return)}}</td><td>${{t.exit_reason}}</td>
          </tr>`).join('')}}
        </table>
      </div>
    </div>
  </div>`;
}}

document.getElementById('root').innerHTML = html;
if (DATA.daily) makeChart('dailyChart', DATA.daily.chart);
if (DATA.day) makeChart('dayChart', DATA.day.chart);
</script>
</body>
</html>
"""


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def build():
    data = {"daily": _daily_section(), "day": _day_section()}
    # TEMPLATE's CSS/JS braces are doubled (leftover f-string-style escaping);
    # undo that on the template ALONE, before the JSON goes in - collapsing
    # braces afterward would also mangle genuine "}}"/"{{" runs inside the
    # JSON itself (adjacent closing braces from nested objects).
    template = TEMPLATE.replace("{{", "{").replace("}}", "}")
    html = template.replace("__DATA_JSON__", json.dumps(data, default=_json_default))
    out_path = REPORTS / "dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"Dashboard written to {path}")
