"""Check the need-state target ranges against the real track pool (checklist 5.5). Run BEFORE the pilot.

For every need state in study_config.json it reports
  - how many tracks fit the target well (fit >= 0.8, the same fit score the recommender uses) and perfectly (= 1.0)
  - per descriptor: share of the pool inside that range, i.e. which range is the bottleneck
  - overlap between states (tracks that fit two states well blur the difference between them)
and flags states with too few good tracks. A participant hears ~20-40 tracks per state-steered session and
never repeats a track, so each state needs a few hundred good candidates.

Usage (from app/backend):
  python scripts/check_pool_coverage.py ~/data/pool_final.csv
  python scripts/check_pool_coverage.py data/dev_pool.csv --min-good 20      # dev pool is tiny
Exit code 1 if any state is below --min-good (handy before tagging a release).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from empathy_app import config  # noqa: E402
from empathy_app.pool import VECTOR_COLS, read_pool_csv  # noqa: E402
from empathy_app.recommender import target_fit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("csv", type=Path)
ap.add_argument("--min-good", type=int, default=150, help="minimum tracks with fit >= 0.8 per state")
args = ap.parse_args()

pool = read_pool_csv(args.csv)
idx = np.arange(len(pool.ids))
states = {k: v["target"] for k, v in config.STUDY["need_states"].items() if v["target"]}
print(f"Pool: {len(pool.ids)} tracks from {args.csv}\n")

print("Descriptor distribution (5th / 25th / 50th / 75th / 95th percentile):")
for j, c in enumerate(VECTOR_COLS):
    q = np.percentile(pool.raw[:, j], [5, 25, 50, 75, 95])
    print(f"  {c:<17}" + "  ".join(f"{v:7.2f}" for v in q))
print()

good, problems = {}, []
for name, target in states.items():
    fit = target_fit(pool, idx, name)
    good[name] = fit >= 0.8
    n_good, n_perfect = int(good[name].sum()), int((fit >= 0.999).sum())
    flag = "OK " if n_good >= args.min_good else "LOW"
    print(f"[{flag}] {name:<10} fit>=0.8: {n_good:5d} ({100 * n_good / len(idx):4.1f}%)   perfect: {n_perfect:5d}")
    for col, (lo, hi) in target.items():
        x = pool.raw[:, VECTOR_COLS.index(col)]
        inside = float(((x >= lo) & (x <= hi)).mean())
        print(f"        {col:<17} [{lo:g}, {hi:g}]  inside: {100 * inside:5.1f}%   pool median {np.median(x):.2f}")
    if n_good < args.min_good:
        worst = min(target, key=lambda c: ((pool.raw[:, VECTOR_COLS.index(c)] >= target[c][0]) &
                                           (pool.raw[:, VECTOR_COLS.index(c)] <= target[c][1])).mean())
        problems.append(f"{name}: only {n_good} good tracks; widen '{worst}' first (narrowest share of the pool)")
    print()

names = list(good)
print("Overlap (tracks good for both states):")
for i, a in enumerate(names):
    for b in names[i + 1:]:
        both = int((good[a] & good[b]).sum())
        share = both / max(1, min(good[a].sum(), good[b].sum()))
        print(f"  {a} & {b}: {both} ({100 * share:.0f}% of the smaller set)" + ("   <- states hard to tell apart" if share > 0.5 else ""))

print()
if problems:
    print("ACTION NEEDED (edit need_states in study_config.json, then re-run):")
    for p in problems:
        print("  - " + p)
    sys.exit(1)
print(f"All need states have >= {args.min_good} well-fitting tracks.")
