"""Shared champion/challenger machinery for both engines.

This is what "the bot learns from its trades" means here, concretely:
after a backtest, try a bounded set of nearby parameter variations
("challengers"), score each one on the SAME data the current "champion"
was scored on, and only replace the champion if a challenger clearly beats
it and still respects the risk limits. Every attempt is logged, win or
lose, so nothing is learned silently - and every promotion keeps a dated
backup of what it replaced, so an old version can always be restored.

This is NOT a machine-learning model. It is a disciplined, auditable
parameter search - the same kind of change we made by hand earlier in this
project, just run automatically and bounded so it can't quietly overfit by
trying hundreds of variations until something sticks.
"""
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

MAX_EXPERIMENTS_PER_RUN = 6   # keeps each learning run small and auditable,
                               # in the spirit of your "20 experiments/quarter" cap


@dataclass
class Experiment:
    params: dict
    score: float
    guard_ok: bool
    guard_detail: str
    is_champion: bool = False


def load_champion(path: Path, defaults: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return dict(defaults)


def save_champion(path: Path, params: dict, reason: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
        shutil.copy(path, backup)
    payload = dict(params)
    payload["_promoted_at"] = datetime.now().isoformat(timespec="seconds")
    payload["_reason"] = reason
    path.write_text(json.dumps(payload, indent=2))


def log_experiments(log_path: Path, engine: str, run_timestamp: str, experiments: list[Experiment],
                     winner: Experiment | None):
    """`winner` must be the exact Experiment object `pick_promotion` returned
    (or None) - inferring it after the fact (e.g. "whichever scored highest")
    is wrong whenever the top scorer failed its guard."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in experiments:
        rows.append({
            "run_timestamp": run_timestamp,
            "engine": engine,
            "params": json.dumps(e.params),
            "score": round(e.score, 5) if e.score is not None else None,
            "guard_ok": e.guard_ok,
            "guard_detail": e.guard_detail,
            "is_champion": e.is_champion,
            "promoted_this_run": e is winner,
        })
    df = pd.DataFrame(rows)
    if log_path.exists():
        df.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df.to_csv(log_path, index=False)


def pick_promotion(champion_exp: Experiment, challengers: list[Experiment], min_improvement: float):
    """Best challenger wins only if it clears the guard AND beats the champion
    by at least min_improvement. Ties and small, noisy gains do not promote -
    this is what keeps the search from chasing noise."""
    valid = [c for c in challengers if c.guard_ok]
    if not valid:
        return None
    best = max(valid, key=lambda e: e.score)
    if best.score - champion_exp.score >= min_improvement:
        return best
    return None


def perturb_grid(center: dict, steps: dict, max_candidates=MAX_EXPERIMENTS_PER_RUN):
    """One-parameter-at-a-time neighborhood around `center`.

    `steps`: {param_name: [delta1, delta2, ...]} - e.g. {"momentum_lookback": [-21, +21]}.
    Keeps the search local (a hill-climb, not a fresh grid search every time),
    which is both cheaper and less prone to overfitting than re-sweeping
    everything from scratch on every run.
    """
    candidates = []
    for param, deltas in steps.items():
        for d in deltas:
            if len(candidates) >= max_candidates:
                break
            cand = dict(center)
            cand[param] = type(center[param])(center[param] + d)
            candidates.append(cand)
    return candidates
