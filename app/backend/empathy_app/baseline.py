"""Per-participant skip baseline, overall and per time-of-day context (checklist 5.9).

After every session with enough plays, the session skip rate updates
  - the overall baseline      users.baseline_skip            (EMA over sessions)
  - the context baseline      users.baseline_by_context[ctx] (EMA over sessions in that context)
The baseline used for the z-score is the context baseline shrunk toward the overall one:
  b = (n_ctx * ctx + k * overall) / (n_ctx + k)
so a context seen once barely moves it, and a context seen often dominates. Cold start = Study 1 global rate.
"""
import json

from . import config
from .models import User

CFG = config.STUDY["baseline"]


def hour_context(hour: float) -> str:
    h = int(hour) % 24
    for name, (start, end) in CFG["contexts"].items():
        if (start <= h < end) if start < end else (h >= start or h < end):   # ranges may wrap midnight
            return name
    return "other"


def _ctx_table(user: User) -> dict:
    try:
        return json.loads(user.baseline_by_context or "{}")
    except ValueError:
        return {}


def get_baseline(user: User, hour: float) -> tuple[float, str, int]:
    """Returns (baseline used for features, context name, number of past sessions in that context)."""
    ctx = hour_context(hour)
    entry = _ctx_table(user).get(ctx)
    if not entry:
        return user.baseline_skip, ctx, 0
    n, k = entry["n"], float(CFG["shrinkage_k"])
    return (n * entry["p"] + k * user.baseline_skip) / (n + k), ctx, n


def update_baseline(user: User, session_skip_rate: float, n_plays: int, hour: float) -> None:
    if n_plays < int(CFG["min_plays_per_session"]):
        return
    a = float(CFG["ema_alpha"])
    table = _ctx_table(user)
    ctx = hour_context(hour)
    prev = table.get(ctx)
    # First session in a context = its own rate (the shrinkage in get_baseline damps a single noisy session);
    # later sessions update it by EMA.
    p = session_skip_rate if prev is None else a * session_skip_rate + (1 - a) * prev["p"]
    table[ctx] = {"p": round(p, 5), "n": (prev or {"n": 0})["n"] + 1}
    user.baseline_by_context = json.dumps(table)
    user.baseline_skip = a * session_skip_rate + (1 - a) * user.baseline_skip
    user.baseline_n_sessions += 1
