"""Study 2 data preparation (checklist 5.1): raw CSV exports -> clean, analysis-ready tables.

Usage:
  python analysis/prepare_study2.py analysis/data/raw/<export-folder> [--include-pilot] [--min-plays 3]

Writes analysis/data/processed/<export-folder>/  (git-ignored):
  sessions_clean.csv      one row per participant x condition: DVs, self-reports, behaviour, one-hot context.
                          THE table for Phase 8 statistics (Friedman / Wilcoxon / mixed models).
  plays_clean.csv         one row per track played, with the decision that chose it and the probe that followed
  probes_clean.csv        in-session fit ratings (1-5) with condition and position
  decisions_features.csv  one row per recommender decision: flattened live features + labels
                          (need-state label, next-track skip, probe rating) for analysis/train_need_state.py
  tracks.csv              copy of the pool's descriptors (to replay the Condition B rules offline)
  exclusions.csv          every excluded session / participant and why
  quality_report.txt      counts and data-quality flags (also printed)

Exclusion rules (reported, never silent): pilot participants (unless --include-pilot), sessions not finished or
abandoned, sessions with fewer than --min-plays finished tracks. Numeric scaling is NOT done here: models scale
inside their cross-validation folds (see train_need_state.py) so test folds never leak into the scaler.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STUDY = json.loads((ROOT / "app" / "backend" / "study_config.json").read_text(encoding="utf-8"))

ap = argparse.ArgumentParser()
ap.add_argument("raw_dir", type=Path)
ap.add_argument("--out", type=Path, default=None)
ap.add_argument("--include-pilot", action="store_true")
ap.add_argument("--min-plays", type=int, default=3)
args = ap.parse_args()
out = args.out or ROOT / "analysis" / "data" / "processed" / args.raw_dir.name
out.mkdir(parents=True, exist_ok=True)
report: list[str] = []


def say(msg=""):
    print(msg)
    report.append(msg)


def load(name):
    p = args.raw_dir / f"{name}.csv"
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 0 else pd.DataFrame()


def as_bool(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def hour_context(h):
    h = int(h) % 24
    for name, (a, b) in STUDY["baseline"]["contexts"].items():
        if (a <= h < b) if a < b else (h >= a or h < b):
            return name
    return "other"


users, sessions, plays = load("users"), load("sessions"), load("plays")
events, decisions, reports = load("events"), load("decisions"), load("self_reports")
if users.empty or sessions.empty:
    raise SystemExit("No users/sessions in this export.")

say(f"Export: {args.raw_dir}")
say(f"Raw: {len(users)} participants, {len(sessions)} sessions, {len(plays)} plays, {len(events)} events, "
    f"{len(decisions)} decisions, {len(reports)} self-reports")

# ------------------------------------------------------------------ exclusions
users["is_pilot"] = as_bool(users["is_pilot"])
excl = []
if not args.include_pilot:
    for uid in users.loc[users.is_pilot, "id"]:
        excl.append({"level": "participant", "id": uid, "reason": "pilot participant"})
    users = users[~users.is_pilot]
sessions = sessions[sessions.user_id.isin(users.id)]

plays["finished"] = plays["end_reason"].notna()
n_fin = plays[plays.finished].groupby("session_id").size()
sessions["n_plays"] = sessions["id"].map(n_fin).fillna(0).astype(int)
for _, s in sessions.iterrows():
    reason = None
    if s.end_reason == "abandoned":
        reason = "abandoned (participant left mid-session)"
    elif s.status != "done":
        reason = f"not finished (status={s.status})"
    elif s.n_plays < args.min_plays:
        reason = f"too short ({s.n_plays} finished tracks < {args.min_plays})"
    if reason:
        excl.append({"level": "session", "id": s.id, "user_id": s.user_id, "condition": s.condition, "reason": reason})
bad = {e["id"] for e in excl if e["level"] == "session"}
sessions = sessions[~sessions.id.isin(bad)].copy()
pd.DataFrame(excl, columns=["level", "id", "user_id", "condition", "reason"]).to_csv(out / "exclusions.csv", index=False)
say(f"Excluded: {sum(e['level'] == 'participant' for e in excl)} participants, {len(bad)} sessions "
    f"(details in exclusions.csv)")

sid = set(sessions.id)
plays = plays[plays.session_id.isin(sid) & plays.finished].copy()
reports = reports[reports.session_id.isin(sid)].copy() if not reports.empty else reports
events = events[events.session_id.isin(sid)].copy() if not events.empty else events
decisions = decisions[decisions.session_id.isin(sid)].copy() if not decisions.empty else decisions

# ------------------------------------------------------------------ session-level table
s = sessions.rename(columns={"id": "session_id"})[
    ["session_id", "user_id", "condition", "session_index", "start_hour_local", "tz_offset_min",
     "pre_need_state", "activity", "end_reason", "started_at", "ended_at", "n_plays"]].copy()
s = s.merge(users[["id", "latin_row", "condition_order"]].rename(columns={"id": "user_id"}), on="user_id", how="left")
s["order_position"] = s["session_index"] + 1                       # 1st / 2nd / 3rd session -> order effects
s["hour_context"] = s["start_hour_local"].map(hour_context)

# self-reports: pre and post (valence/arousal, need), post Likert answers
pre = reports[reports.kind == "pre"].drop_duplicates("session_id", keep="last")
post = reports[reports.kind == "post"].drop_duplicates("session_id", keep="last")
s = s.merge(pre[["session_id", "valence", "arousal"]].rename(columns={"valence": "pre_valence", "arousal": "pre_arousal"}),
            on="session_id", how="left")
s = s.merge(post[["session_id", "need_state", "valence", "arousal", "open_text"]]
            .rename(columns={"need_state": "post_need_state", "valence": "post_valence", "arousal": "post_arousal"}),
            on="session_id", how="left")
s["delta_valence"] = s["post_valence"] - s["pre_valence"]
s["delta_arousal"] = s["post_arousal"] - s["pre_arousal"]

items = STUDY["post_session"]["items"]
lo, hi = STUDY["post_session"]["scale"]["min"], STUDY["post_session"]["scale"]["max"]
ans = post.set_index("session_id")["answers"].dropna().map(json.loads)
for it in items:
    s[f"q_{it['id']}"] = s["session_id"].map(lambda x, k=it["id"]: ans.get(x, {}).get(k, np.nan))
# DVs: mean of the raw items per construct (effort: higher = MORE effort, as asked)
for dv in dict.fromkeys(it["dv"] for it in items):
    cols = [f"q_{it['id']}" for it in items if it["dv"] == dv]
    s[f"dv_{dv}"] = s[cols].mean(axis=1)
# One overall "positive experience" score with reverse-coded items flipped (e.g. effort)
flipped = [(lo + hi - s[f"q_{it['id']}"]) if it.get("reverse") else s[f"q_{it['id']}"] for it in items]
s["dv_overall_positive"] = pd.concat(flipped, axis=1).mean(axis=1)
s["post_missing"] = s["post_valence"].isna()

# in-session fit probes
probes = reports[reports.kind == "probe"].copy()
probes["skipped"] = as_bool(probes["skipped"]) | probes["fit_rating"].isna()
pg = probes.groupby("session_id")
s["probe_fit_mean"] = s["session_id"].map(pg["fit_rating"].mean())
s["probe_n_answered"] = s["session_id"].map(pg.apply(lambda d: int((~d.skipped).sum()), include_groups=False)).fillna(0).astype(int)
s["probe_n_skipped"] = s["session_id"].map(pg["skipped"].sum()).fillna(0).astype(int)

# behaviour from plays
plays["unattended"] = (plays["hidden_sec"].fillna(0) > 0.5 * plays["listened_sec"].clip(lower=1)).astype(int)
plays["vol_delta"] = plays["vol_end"] - plays["vol_start"]
g = plays.groupby("session_id")
beh = pd.DataFrame({
    "skip_rate": g["skip_50"].mean(),
    "early_skip_rate": g["skip_30"].mean(),
    "mean_played_pct": g["played_pct"].mean(),
    "listened_min": g["listened_sec"].sum() / 60,
    "n_seeks": g["n_seeks"].sum(),
    "n_replays": g["n_replays"].sum(),
    "n_pauses": g["n_pauses"].sum(),
    "n_volume_changes": g["n_volume_changes"].sum(),
    "volume_net_change": g["vol_delta"].sum(),
    "mean_volume": g["vol_end"].mean(),
    "unattended_track_share": g["unattended"].mean(),
})
s = s.merge(beh, left_on="session_id", right_index=True, how="left")
# Effort from logs (8.2): explicit control actions per track
s["control_actions_per_track"] = (s[["n_seeks", "n_replays", "n_volume_changes"]].sum(axis=1)
                                  + s["skip_rate"] * s["n_plays"]) / s["n_plays"]

# events: mood chip use, playback problems
if not events.empty:
    ev = events.groupby(["session_id", "event_type"]).size().unstack(fill_value=0)
    for col, name in [("mood_chip", "n_mood_chip"), ("audio_error", "n_audio_errors"), ("stall", "n_stalls"),
                      ("visibility_hidden", "n_tab_hidden"), ("session_suspend", "n_suspends"),
                      ("session_resume", "n_resumes")]:
        s[name] = s["session_id"].map(ev[col] if col in ev else pd.Series(dtype=float)).fillna(0).astype(int)

# recommender: how often it steered
if not decisions.empty:
    decisions["triggered"] = as_bool(decisions["triggered"])
    dg = decisions.groupby("session_id")
    s["n_decisions"] = s["session_id"].map(dg.size()).fillna(0).astype(int)
    s["n_triggers"] = s["session_id"].map(dg["triggered"].sum()).fillna(0).astype(int)
    s["share_steered"] = s["session_id"].map(dg["lambda_used"].apply(lambda x: float((x > 0).mean())))

# one-hot context variables (5.1)
s["activity"] = s["activity"].astype("object").fillna("Not given")
onehot = pd.get_dummies(s[["condition", "activity", "hour_context", "pre_need_state"]],
                        prefix=["cond", "act", "ctx", "pre_need"], dtype=int)
onehot.columns = [c.lower().replace(" / ", "_").replace(" ", "_") for c in onehot.columns]
s = pd.concat([s, onehot], axis=1)
s = s.sort_values(["user_id", "order_position"])
s.to_csv(out / "sessions_clean.csv", index=False)

# ------------------------------------------------------------------ play / probe / decision tables
cond = s.set_index("session_id")["condition"]
plays["condition"] = plays["session_id"].map(cond)
probe_by_pos = probes[~probes.skipped].set_index(["session_id", "queue_position"])["fit_rating"]
plays["probe_fit_after"] = [probe_by_pos.get((a, b), np.nan) for a, b in zip(plays.session_id, plays.queue_position)]
if not decisions.empty:
    cols = ["triggered", "inferred_state", "target_state", "lambda_used", "skip_prob", "confidence", "queue_kept"]
    dsel = decisions.set_index("id")[[c for c in cols if c in decisions.columns]]   # queue_kept: newer exports only
    plays = plays.merge(dsel.add_prefix("dec_"), left_on="decision_id", right_index=True, how="left")
plays.drop(columns=["finished"]).to_csv(out / "plays_clean.csv", index=False)

probes["condition"] = probes["session_id"].map(cond)
probes[["session_id", "user_id", "condition", "queue_position", "track_id", "fit_rating", "skipped", "client_ts_ms"]] \
    .to_csv(out / "probes_clean.csv", index=False)

if not decisions.empty:
    feats = pd.json_normalize(decisions["features"].map(json.loads))
    for c in feats.columns:                      # list features (window track ids) -> JSON strings, kept for rule replay
        if feats[c].map(lambda v: isinstance(v, list)).any():
            feats[c] = feats[c].map(json.dumps)
    d = pd.concat([decisions.drop(columns=["features", "queue"]).reset_index(drop=True), feats], axis=1)
    d["user_id"] = d["session_id"].map(s.set_index("session_id")["user_id"])
    # Label: the most recent explicit need report known at decision time = pre-session need, updated by any mood
    # chip pressed during an EARLIER track (the chip applies from the next boundary).
    pre_need = s.set_index("session_id")["pre_need_state"]
    chips = events[events.event_type == "mood_chip"] if not events.empty else pd.DataFrame(columns=["session_id"])
    chip_list = {k: [(int(r.queue_position), json.loads(r.payload)["mood"]) for r in v.itertuples()]
                 for k, v in chips.groupby("session_id")}
    d["label_need"] = [next((m for q, m in reversed(chip_list.get(sx, [])) if q < p), pre_need.get(sx))
                       for sx, p in zip(d.session_id, d.for_queue_position)]
    d["post_need_state"] = d["session_id"].map(s.set_index("session_id")["post_need_state"])
    # Outcomes of the track this decision chose (position = for_queue_position)
    pk = plays.set_index(["session_id", "queue_position"])
    d["next_skip_50"] = [pk["skip_50"].get((a, b), np.nan) for a, b in zip(d.session_id, d.for_queue_position)]
    d["next_skip_30"] = [pk["skip_30"].get((a, b), np.nan) for a, b in zip(d.session_id, d.for_queue_position)]
    d["probe_fit_after"] = [probe_by_pos.get((a, b), np.nan) for a, b in zip(d.session_id, d.for_queue_position)]
    d.to_csv(out / "decisions_features.csv", index=False)

# track descriptors (pool metadata only, no participant data): needed to replay the B rules offline
tracks = load("tracks")
if not tracks.empty:
    tracks.to_csv(out / "tracks.csv", index=False)

# ------------------------------------------------------------------ quality report
say()
say(f"Kept: {s.user_id.nunique()} participants, {len(s)} sessions, {len(plays)} plays")
say("Sessions per condition: " + ", ".join(f"{k}={v}" for k, v in s.condition.value_counts().sort_index().items()))
complete = s.groupby("user_id").condition.nunique()
say(f"Participants with all {len(STUDY['conditions'])} conditions: {(complete == len(STUDY['conditions'])).sum()} "
    f"(needed for within-subject tests)")
say(f"Order positions: " + ", ".join(f"{c}: {sorted(s[s.condition == c].order_position.tolist())}" for c in sorted(s.condition.unique())))
flags = {
    "sessions missing post-questionnaire": int(s.post_missing.sum()),
    "sessions with no answered probe": int((s.probe_n_answered == 0).sum()),
    "sessions with > 50% tracks played in a hidden tab": int((s.unattended_track_share > 0.5).sum()),
    "sessions with audio errors": int((s.get("n_audio_errors", pd.Series(0)) > 0).sum()),
    "plays with played_pct missing": int(plays.played_pct.isna().sum()),
}
say("Data-quality flags:")
for k, v in flags.items():
    say(f"  {k}: {v}")
say(f"\nWrote {out}")
(out / "quality_report.txt").write_text("\n".join(report), encoding="utf-8")
