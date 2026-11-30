"""Simulate participants against the real API to dry-run the analysis pipeline before the pilot.

Each fake participant has a hidden "true need" per session (night -> more wind_down), reports it before the
session (mostly honestly), skips tracks that fit it badly, lowers the volume on energetic tracks when winding
down, answers fit probes from how well recent tracks fit, sometimes changes need mid-session (and in condition C
presses the mood chip), and fills in the post questionnaire.

THE OUTPUT IS FAKE. It exists only to test scripts (prepare_study2.py, train_need_state.py). Never analyse or
report it as results. The folder name starts with SIMULATED_ so it cannot be confused with an export.

Usage (from app/backend):
  python scripts/simulate_participants.py --n 24 [--pool data/dev_pool.csv --ext wav]
Writes ../../analysis/data/raw/SIMULATED_<n>p/<table>.csv
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--pool", default=str(BACKEND / "data" / "dev_pool.csv"))
ap.add_argument("--ext", default="wav")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", type=Path, default=None, help="default: analysis/data/raw/SIMULATED_<n>p")
args = ap.parse_args()

tmp = Path(tempfile.mkdtemp(prefix="empathy_sim_"))
os.environ.update({"DATABASE_URL": f"sqlite:///{(tmp / 'sim.db').as_posix()}", "POOL_CSV": args.pool,
                   "AUDIO_EXT": args.ext, "ADMIN_TOKEN": "sim", "SERVE_FRONTEND": "0"})

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from empathy_app.main import app  # noqa: E402
from empathy_app.pool import read_pool_csv  # noqa: E402
from empathy_app.recommender import target_fit  # noqa: E402

rng = random.Random(args.seed)
pool = read_pool_csv(Path(args.pool))
STATES = ["wind_down", "focus", "energize", "no_change"]
fit_cache = {s: dict(zip(pool.ids.tolist(), target_fit(pool, np.arange(len(pool.ids)), s))) for s in STATES}
energy = dict(zip(pool.ids.tolist(), pool.unit[:, 0]))
T0 = 1_796_000_000_000
sig = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731


def true_need(hour):
    w = {"wind_down": 3 if hour >= 21 or hour < 5 else 1, "focus": 3 if 8 <= hour < 18 else 1,
         "energize": 2 if 6 <= hour < 12 else 1, "no_change": 1}
    return rng.choices(list(w), weights=list(w.values()))[0]


def simulate_session(c, uid, cfg, picky):
    hour = rng.choice([8, 10, 13, 15, 19, 22, 23, 0])
    sess = c.post("/api/sessions", json={"user_id": uid, "local_hour": hour, "tz_offset_min": 480}).json()
    sid, cond = sess["session_id"], sess["condition"]
    need = true_need(hour)
    reported = need if rng.random() < 0.85 else rng.choice(STATES)
    va = {"wind_down": (-0.3, 0.5), "focus": (0.1, 0.1), "energize": (-0.2, -0.6), "no_change": (0.4, 0.0)}[need]
    activity = rng.choice(cfg["pre_session"]["activities"])
    play = c.post(f"/api/sessions/{sid}/pre", json={"need_state": reported, "activity": activity, "valence": va[0], "arousal": va[1],
                                                   "local_hour": hour}).json()
    vol, fits, t, events = 0.8, [], T0 + rng.randint(0, 10**9), []
    for i in range(rng.randint(8, 14)):
        tid, dur = play["track"]["track_id"], play["track"]["duration"]
        f = fit_cache[need][tid] if need != "no_change" else 0.6
        fits.append(f)
        p_skip = sig(picky * (0.55 - f) * 6)
        skipped = rng.random() < p_skip
        pct = rng.uniform(0.05, 0.45) if skipped else rng.uniform(0.85, 1.0)
        v0 = vol
        if need == "wind_down" and energy[tid] > 0.6 and rng.random() < 0.6:
            vol = max(0.2, vol - 0.2)
        elif need == "energize" and energy[tid] < 0.4 and rng.random() < 0.4:
            vol = min(1.0, vol + 0.15)
        start = t
        t += int(dur * pct * 1000) + 500
        fin = {"play_id": play["play_id"], "end_reason": "next" if skipped else "ended", "duration_sec": dur,
               "listened_sec": round(dur * pct, 2), "max_position_sec": round(dur * pct, 2), "started_at_ms": start,
               "ended_at_ms": t, "vol_start": v0, "vol_end": vol, "vol_min": min(v0, vol),
               "n_volume_changes": int(vol != v0), "hidden_sec": dur * pct if rng.random() < 0.05 else 0}
        # mid-session change of need; in C the participant tells the app via the chip
        if rng.random() < 0.08:
            need = rng.choice([s for s in STATES if s != need])
            if cond == "C" and rng.random() < 0.8:
                c.post(f"/api/sessions/{sid}/mood", json={"mood": need})
                events.append({"client_event_id": f"{sid[:8]}-chip-{i}", "user_id": uid, "session_id": sid,
                               "condition": cond, "track_id": tid, "queue_position": play["queue_position"],
                               "event_type": "mood_chip", "client_ts_ms": start + 1000, "payload": {"mood": need}})
        prev = play
        play = c.post(f"/api/sessions/{sid}/advance", json={"finished": fin, "local_hour": hour}).json()
        if play["probe_due"]:
            r = int(np.clip(round(1 + 4 * np.mean(fits[-4:]) + rng.gauss(0, 0.6)), 1, 5))
            c.post(f"/api/sessions/{sid}/probe", json={"queue_position": prev["queue_position"],
                                                        "track_id": prev["track"]["track_id"],
                                                        "fit_rating": r if rng.random() < 0.9 else None,
                                                        "skipped": False})
    c.post(f"/api/sessions/{sid}/end", json={"finished": {"play_id": play["play_id"], "end_reason": "session_end",
                                                          "listened_sec": 5}, "reason": "target_reached"})
    if events:
        c.post("/api/events", json={"events": events})
    m = float(np.mean(fits))
    ans = {it["id"]: int(np.clip(round(1 + 4 * (1 - m if it.get("reverse") else m) + rng.gauss(0, 0.7)), 1, 5))
           for it in cfg["post_session"]["items"]}
    c.post(f"/api/sessions/{sid}/post", json={"need_state": need, "valence": va[0] + 0.3 * (m - 0.5),
                                             "arousal": va[1], "answers": ans})


with TestClient(app) as c:
    cfg = c.get("/api/config").json()
    for k in range(args.n):
        uid = c.post("/api/users", json={"consent": True, "consent_version": cfg["consent_version"]}).json()["user_id"]
        tracks = c.get(f"/api/users/{uid}/onboarding").json()["tracks"]
        c.post(f"/api/users/{uid}/ratings", json={"ratings": [{"track_id": t["track_id"], "rating": rng.choice([1, 1, -1])}
                                                              for t in tracks]})
        picky = rng.uniform(0.6, 1.6)
        for _ in range(3):
            simulate_session(c, uid, cfg, picky)
        print(f"participant {k + 1}/{args.n}", end="\r")
    out = args.out or BACKEND.parent.parent / "analysis" / "data" / "raw" / f"SIMULATED_{args.n}p"
    out.mkdir(parents=True, exist_ok=True)
    for t in ["users", "sessions", "plays", "events", "decisions", "self_reports", "ratings", "tracks"]:
        (out / f"{t}.csv").write_text(c.get(f"/api/admin/export/{t}.csv", headers={"X-Admin-Token": "sim"}).text,
                                      encoding="utf-8")
print(f"\nSIMULATED data (not real!) -> {out}")
