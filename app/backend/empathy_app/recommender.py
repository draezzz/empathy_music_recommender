"""Adaptive "Up Next" queue for conditions A / B / C.

A  history/taste only: item-kNN over Echonest descriptors from onboarding likes + tracks completed in-session.
B  inferred state: Study 1 seed rules (skip burst + z-score + LightGBM confidence) decide whether to act;
   the direction (wind_down / focus / energize) comes from what was skipped, volume moves and hour of day.
   Low confidence -> no_change (same as A). Steering decays over the following tracks unless re-triggered.
C  explicit mood: the need state picked before the session (or via the mood chip) sets the target.

score = lambda * fit(track, target ranges) + (1 - lambda) * taste(track) - decaying skip penalty (B only),
then MMR re-ranking for variety. The queue is only recomputed at track boundaries.

This is the Phase 4 working version. Phase 5 tunes lambda, target ranges and rules in study_config.json.
"""
import json
import logging

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .baseline import get_baseline
from .features import STUDY1_FEATURES, compute_features
from .models import Decision, ListeningSession, Play, Rating, User
from .pool import VECTOR_COLS, Pool, get_pool

log = logging.getLogger("empathy.recommender")
RK = config.STUDY["ranking"]
INF = config.STUDY["inference"]


# ---------------------------------------------------------------- Study 1 model (optional)
class Study1Model:
    """Loads lgbm_study1.joblib if lightgbm is installed; otherwise the rules use empirical rates."""

    def __init__(self):
        self.model, self.features, self.error = None, STUDY1_FEATURES, None
        try:
            import joblib
            bundle = joblib.load(config.STUDY1_MODEL)
            self.model, self.features = bundle["model"], bundle.get("features", STUDY1_FEATURES)
            log.info("Loaded Study 1 model from %s", config.STUDY1_MODEL)
        except Exception as e:  # missing file, lightgbm not installed, version mismatch
            self.error = f"{type(e).__name__}: {e}"
            log.warning("Study 1 model not loaded (%s); using rules-only confidence", self.error)

    def predict(self, feats: dict) -> float | None:
        if self.model is None or feats.get("n_plays", 0) == 0:
            return None
        row = [[float(feats[f]) for f in self.features]]
        try:
            import pandas as pd
            row = pd.DataFrame(row, columns=self.features)
        except ImportError:
            pass
        return float(self.model.predict_proba(row)[0, 1])


_MODEL: Study1Model | None = None


def study1_model() -> Study1Model:
    global _MODEL
    if _MODEL is None:
        _MODEL = Study1Model()
    return _MODEL


# ---------------------------------------------------------------- scoring helpers
def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a @ b.T


def taste_scores(pool: Pool, cand: np.ndarray, pos_ids, neg_ids) -> np.ndarray:
    """Item-kNN: mean similarity to the k most similar liked/completed tracks, minus half that for dislikes. 0-1."""
    k = int(RK["knn_k"])
    pos, neg = pool.rows(pos_ids), pool.rows(neg_ids)
    if not pos:                                   # cold start: no likes yet -> neutral taste
        return np.full(len(cand), 0.5)
    sims = _cos(pool.z[cand], pool.z[pos])
    kk = min(k, sims.shape[1])
    s = np.sort(sims, axis=1)[:, -kk:].mean(1)
    if neg:
        ns = _cos(pool.z[cand], pool.z[neg])
        kn = min(k, ns.shape[1])
        s = s - 0.5 * np.sort(ns, axis=1)[:, -kn:].mean(1)
    return np.clip((s + 1) / 2, 0, 1)


def target_fit(pool: Pool, cand: np.ndarray, state: str | None) -> np.ndarray:
    """1 = inside every target range of the need state; drops linearly with distance outside (0.3 unit = 0)."""
    target = config.STUDY["need_states"].get(state or "no_change", {}).get("target", {})
    if not target:
        return np.full(len(cand), 0.5)
    dists = []
    for col, (lo, hi) in target.items():
        j = VECTOR_COLS.index(col)
        x = pool.raw[cand, j]
        if col == "tempo":                         # compare tempo in the same 0-1 scale as the pool
            x, lo, hi = (x - 60) / 140, (lo - 60) / 140, (hi - 60) / 140
        dists.append(np.maximum(0, lo - x) + np.maximum(0, x - hi))
    return 1 - np.clip(np.mean(dists, axis=0) / 0.3, 0, 1)


def mmr(pool: Pool, cand: np.ndarray, scores: np.ndarray, n: int, prior_rows: list[int] | None = None) -> list[int]:
    """prior_rows: pool rows already picked before this list (the song playing now, for a mid-song refresh), so
    the variety penalty treats them as chosen and an unchanged situation reproduces the same list."""
    lam = float(RK["mmr_lambda"])
    top = np.argsort(-scores)[: max(n * 20, 50)]   # re-rank a shortlist for speed
    chosen: list[int] = []
    prior = list(prior_rows or [])
    while top.size and len(chosen) < n:
        rows = [int(cand[c]) for c in chosen] + prior
        if rows:
            red = _cos(pool.z[cand[top]], pool.z[rows]).max(1)
            val = lam * scores[top] - (1 - lam) * red
        else:
            val = scores[top]
        b = int(np.argmax(val))
        chosen.append(int(top[b]))
        top = np.delete(top, b)
    return chosen


# ---------------------------------------------------------------- Condition B inference
def infer_state(feats: dict, skip_prob: float | None, pool: Pool) -> tuple[bool, float, str, str]:
    """Returns (triggered, confidence, inferred_state, reason)."""
    if feats.get("n_plays", 0) == 0:
        return False, 0.0, "no_change", "no plays yet"
    burst = bool(feats["skip_burst"])
    z_elev = feats["skip_rate_zscore"] > float(config.SEED["zscore_elevated_threshold"])
    cutoff = float(config.SEED["confidence_cutoff"])
    if skip_prob is not None:
        conf = skip_prob
    else:  # empirical Study 1 next-skip rates as a stand-in for model probability
        conf = 0.7071 if burst else (0.5 if z_elev else 0.0982)
    triggered = burst and (z_elev or conf >= cutoff)
    reason = f"burst={burst} z={feats['skip_rate_zscore']:.2f} conf={conf:.2f}"
    if not triggered:
        return False, conf, "no_change", reason + " -> below trigger, keep history"

    # Direction of change
    late = int(feats["hour_local"]) in config.STUDY["late_night_hours"]
    skipped = pool.rows(feats["window_skipped_ids"])
    sk_energy = float(pool.unit[skipped, VECTOR_COLS.index("energy")].mean()) if skipped else 0.5
    if feats["volume_delta_last4"] <= INF["volume_drop_delta"]:
        state, why = "wind_down", "volume lowered"
    elif feats["volume_delta_last4"] >= INF["volume_raise_delta"]:
        state, why = "energize", "volume raised"
    elif sk_energy >= INF["skipped_energy_high"]:
        state, why = ("wind_down" if late else "focus"), f"skipped high-energy tracks ({sk_energy:.2f})"
    elif sk_energy <= INF["skipped_energy_low"]:
        state, why = "energize", f"skipped low-energy tracks ({sk_energy:.2f})"
    else:
        state, why = ("wind_down" if late else "focus"), "mixed skips, time-of-day prior"
    if late and state == "focus":
        why += ", late night"
    return True, conf, state, f"{reason} -> {why}"


# ---------------------------------------------------------------- queue building
def build_queue(db: Session, sess: ListeningSession, local_hour: float, keep: list[int] | None = None,
                persist: bool = True, live_volume: tuple[float, float] | None = None,
                after_track: int | None = None) -> Decision:
    """Decide the track for the next queue position and the visible Up Next list; stores a Decision row.

    keep: the Up Next list the participant was looking at. Those tracks stay first, in the same order, so the song
    they saw as "next" is the one that plays; the ranking only fills the free slots. The features, inference and
    steering are still computed and logged as usual (queue_kept marks that the visible order won).

    persist=False: a mid-song refresh of the visible Up Next list. Nothing is stored and the session queue is left
    to the caller; live_volume adds the volume move of the song still playing.
    """
    pool = get_pool(db)
    user = db.get(User, sess.user_id)
    ratings = db.scalars(select(Rating).where(Rating.user_id == user.id)).all()
    liked = {r.track_id for r in ratings if r.rating > 0}
    disliked = {r.track_id for r in ratings if r.rating < 0}

    plays = db.scalars(select(Play).where(Play.session_id == sess.id, Play.end_reason.is_not(None))
                       .order_by(Play.queue_position)).all()
    baseline, ctx, ctx_n = get_baseline(user, sess.start_hour_local)
    feats = compute_features(plays, baseline, local_hour, liked, disliked, live_volume)
    feats["baseline_context"], feats["baseline_context_sessions"] = ctx, ctx_n
    completed = {p.track_id for p in plays if (p.played_pct or 0) >= RK["completed_played_pct"]}

    # Never repeat a rated track or anything this user has heard in any session (keeps conditions comparable)
    heard = set(db.scalars(select(Play.track_id).join(ListeningSession)
                           .where(ListeningSession.user_id == user.id)).all())
    exclude = heard | liked | disliked
    cand = np.array([i for i, t in enumerate(pool.ids) if int(t) not in exclude], dtype=np.int64)
    if cand.size == 0:
        raise RuntimeError("Track pool exhausted for this user")

    skip_prob = study1_model().predict(feats)
    triggered, conf, inferred, reason = False, None, None, ""
    target, lam, penalty = None, 0.0, np.zeros(cand.size)

    if sess.condition == "A":
        reason = "history/taste only"
    elif sess.condition == "C":
        target = sess.current_mood or sess.pre_need_state or "no_change"
        lam = 0.0 if target == "no_change" else float(RK["lambda_state"])
        reason = f"explicit mood: {target}"
    elif sess.condition == "B":
        triggered, conf, inferred, reason = infer_state(feats, skip_prob, pool)
        if sess.adaptation_paused:
            reason += " | adaptation paused by user"
        elif triggered:
            target, lam = inferred, float(RK["lambda_state"])
        else:  # soft decay of an earlier trigger
            last = db.scalars(select(Decision).where(Decision.session_id == sess.id, Decision.triggered.is_(True))
                              .order_by(Decision.id.desc())).first()
            if last is not None:
                age = len(plays) + 1 - last.for_queue_position
                decayed = float(RK["lambda_state"]) * float(RK["state_decay"]) ** age
                if decayed >= 0.15:
                    target, lam = last.target_state, decayed
                    reason += f" | decaying earlier {target} (lambda {decayed:.2f})"
        # soft, decaying penalty for tracks similar to recent skips
        for age, p in enumerate(reversed(plays)):
            if p.skip_50 and p.track_id in pool.index:
                sim = _cos(pool.z[cand], pool.z[[pool.index[p.track_id]]])[:, 0]
                penalty += float(RK["skip_penalty"]) * float(RK["skip_penalty_decay"]) ** age * np.maximum(sim, 0)

    taste = taste_scores(pool, cand, list(liked | completed), list(disliked))
    fit = target_fit(pool, cand, target)
    score = lam * fit + (1 - lam) * taste - penalty
    n_queue = int(config.STUDY["up_next_length"])
    picks = mmr(pool, cand, score, n_queue,
                [pool.index[after_track]] if after_track is not None and after_track in pool.index else None)

    row = {int(pool.ids[c]): j for j, c in enumerate(cand)}               # track id -> index into cand / scores
    kept = [t for t in dict.fromkeys(keep or []) if t in row][:n_queue]   # still playable, in the order shown
    order = kept + [int(pool.ids[cand[i]]) for i in picks if int(pool.ids[cand[i]]) not in kept]
    if kept:
        reason += f" | kept visible queue ({len(kept)} tracks)"
    queue = [{"track_id": t, "score": round(float(score[row[t]]), 4), "taste": round(float(taste[row[t]]), 4),
              "fit": round(float(fit[row[t]]), 4), "kept": t in kept} for t in order[:n_queue]]
    public_feats = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in feats.items()}
    dec = Decision(
        session_id=sess.id, for_queue_position=len(plays) + 1, condition=sess.condition,
        features=json.dumps(public_feats), skip_prob=skip_prob, triggered=triggered, confidence=conf,
        inferred_state=inferred, target_state=target, lambda_used=lam, reason=reason, queue=json.dumps(queue),
        queue_kept=bool(kept),
    )
    if persist:
        db.add(dec)
        sess.current_queue = json.dumps([q["track_id"] for q in queue])
        db.flush()
    return dec


# ---------------------------------------------------------------- end-of-study takeaway
def end_of_study_music(db: Session, user: User, n_enjoyed: int = 10, n_new: int = 5) -> dict:
    """Shown only after the last session, so it cannot influence any condition.
    enjoyed: tracks played >= completed_played_pct, or rated >= 4 on the fit probe that followed them
    new:     unheard tracks ranked by item-kNN over all of the participant's history (taste only, no state)"""
    from .models import SelfReport  # local import keeps the module header focused on the queue logic
    pool = get_pool(db)
    sess_ids = db.scalars(select(ListeningSession.id).where(ListeningSession.user_id == user.id)).all()
    plays = db.scalars(select(Play).where(Play.session_id.in_(sess_ids), Play.end_reason.is_not(None))).all()
    probes = db.scalars(select(SelfReport).where(SelfReport.session_id.in_(sess_ids), SelfReport.kind == "probe",
                                                 SelfReport.fit_rating.is_not(None))).all()
    high_fit = {(r.session_id, r.queue_position) for r in probes if r.fit_rating >= 4}
    ratings = db.scalars(select(Rating).where(Rating.user_id == user.id)).all()
    liked = {r.track_id for r in ratings if r.rating > 0}
    disliked = {r.track_id for r in ratings if r.rating < 0}

    best: dict[int, tuple] = {}
    for p in plays:
        pct = p.played_pct or 0
        if pct >= RK["completed_played_pct"] or (p.session_id, p.queue_position) in high_fit:
            key = (p.n_replays, pct)
            if p.track_id not in best or key > best[p.track_id]:
                best[p.track_id] = key
    enjoyed = sorted(best, key=lambda t: best[t], reverse=True)[:n_enjoyed]

    skipped = {p.track_id for p in plays if p.skip_50}
    heard = {p.track_id for p in plays} | liked | disliked
    cand = np.array([i for i, t in enumerate(pool.ids) if int(t) not in heard], dtype=np.int64)
    new: list[int] = []
    if cand.size:
        taste = taste_scores(pool, cand, list(liked | set(enjoyed)), list(disliked | skipped))
        new = [int(pool.ids[cand[i]]) for i in mmr(pool, cand, taste, n_new)]
    return {"enjoyed": enjoyed, "new": new}
