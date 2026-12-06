"""Live feature extraction over the last N plays of a session.

Definitions mirror mismatch_detection/src/03_build_features.py so the Study 1 model and thresholds transfer:
  skip_50 = played < 50 %, skip_30 = played < 30 %   (here only when the user pressed Next)
  rolling window = current track + 3 previous tracks in the same session
  skip_burst = >= 2 skips (<50 %) in the window
  user_baseline_skip = the user's prior skip rate (EMA over previous sessions; Study 1 global rate at cold start)
  skip_rate_zscore = (skip_rate_last4 - baseline) / std, with binary std sqrt(p(1-p)), clipped to [-10, 10]
Study 2 adds signals Study 1 could not observe: volume, seeks, wall-clock hour (hour_sin/cos), tab hidden time.
"""
import math

from . import config
from .models import Play

STUDY1_FEATURES = [
    "curr_skip_50", "curr_skip_30", "curr_played_pct",
    "skip_rate_last4", "early_skip_ratio_last4", "skip_burst", "mean_played_pct_last4",
    "session_position", "session_elapsed_sec", "prev_gap_sec", "is_organic",
    "user_baseline_skip", "skip_rate_zscore",
    "prior_like", "prior_dislike",
]


def compute_features(plays: list[Play], baseline_skip: float, local_hour: float,
                     liked: set[int], disliked: set[int], live_volume: tuple[float, float] | None = None) -> dict:
    """plays: finished plays of this session in order (oldest first). The last one is the 'current' track.
    live_volume: (volume at start, volume now) of the track still playing, used when the Up Next list is refreshed
    mid-song so a volume move counts before the song ends. Skip features never use the unfinished track."""
    W = int(config.SEED["rolling_window_tracks"])
    min_skips = int(config.SEED["skip_burst_min_skips"])
    if not plays:
        return {"n_plays": 0, "user_baseline_skip": baseline_skip,
                "hour_sin": math.sin(2 * math.pi * local_hour / 24), "hour_cos": math.cos(2 * math.pi * local_hour / 24)}

    win = plays[-W:]
    cur = plays[-1]
    skips = [p.skip_50 or 0 for p in win]
    early = [p.skip_30 or 0 for p in win]
    pct = [p.played_pct or 0.0 for p in win]
    n = len(win)

    skip_rate = sum(skips) / n
    p = min(max(baseline_skip, 0.01), 0.99)
    std = math.sqrt(p * (1 - p))

    vols = [(q.vol_start, q.vol_end) for q in win if q.vol_start is not None and q.vol_end is not None]
    vol_delta = (vols[-1][1] - vols[0][0]) if vols else 0.0
    vol_drops = sum(1 for a, b in vols if b < a - 0.02)
    if live_volume is not None:
        live_start, live_now = live_volume
        vol_delta = live_now - (vols[0][0] if vols else live_start)
        vol_drops += int(live_now < live_start - 0.02)

    gap = 0.0
    if len(plays) >= 2 and cur.started_at_ms and plays[-2].started_at_ms:
        gap = max(0.0, (cur.started_at_ms - plays[-2].started_at_ms) / 1000.0)

    return {
        # --- Study 1 feature set (same names, same definitions) ---
        "curr_skip_50": cur.skip_50 or 0,
        "curr_skip_30": cur.skip_30 or 0,
        "curr_played_pct": cur.played_pct or 0.0,
        "skip_rate_last4": skip_rate,
        "early_skip_ratio_last4": sum(early) / n,
        "skip_burst": int(sum(skips) >= min_skips),
        "mean_played_pct_last4": sum(pct) / n,
        "session_position": len(plays),
        "session_elapsed_sec": sum(q.listened_sec or 0.0 for q in plays),
        "prev_gap_sec": gap,
        "is_organic": 0,                                    # every Study 2 track is system-recommended
        "user_baseline_skip": baseline_skip,
        "skip_rate_zscore": max(-10.0, min(10.0, (skip_rate - baseline_skip) / (std + 1e-4))),
        "prior_like": int(cur.track_id in liked),
        "prior_dislike": int(cur.track_id in disliked),
        # --- Study 2 additions ---
        "n_plays": len(plays),
        "repeat_count_last4": sum(q.n_replays for q in win),
        "seek_count_last4": sum(q.n_seeks for q in win),
        "volume_delta_last4": vol_delta,
        "volume_drops_last4": vol_drops,
        "hidden_sec_last4": sum(q.hidden_sec for q in win),
        "session_minutes": sum(q.listened_sec or 0.0 for q in plays) / 60.0,
        "hour_local": local_hour,
        "hour_sin": math.sin(2 * math.pi * local_hour / 24),
        "hour_cos": math.cos(2 * math.pi * local_hour / 24),
        "window_track_ids": [q.track_id for q in win],
        "window_skipped_ids": [q.track_id for q in win if q.skip_50],
    }
