"""Track pool: load pool_final.csv into the tracks table and keep a feature matrix in memory."""
"""Track pool: load pool_final.csv into the tracks table and keep a feature matrix in memory.

Two kinds of pool share one CSV layout:
  - FMA / dev pool: self-hosted audio files at audio_path (<sub>/<id>.mp3 by default).
  - Familiar-songs pool (scripts/build_pop_pool.py): a youtube_id per track, streamed with the YouTube IFrame
    player in the browser, plus an origin column ("opm" / "western"). audio_path stays empty.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .models import Track

# Echonest descriptors used for similarity. Tempo is scaled to 0-1 (60-200 BPM) so all dims are comparable.
VECTOR_COLS = ["energy", "valence", "acousticness", "danceability", "instrumentalness", "speechiness", "tempo"]


def audio_rel_path(track_id: int) -> str:
    s = f"{track_id:06d}"
    return f"{s[:3]}/{s}.{config.AUDIO_EXT}"


def _f(row, key, default=0.0):
    try:
        v = float(row.get(key, ""))
        return v if v == v else default  # NaN -> default
    except (TypeError, ValueError):
        return default


def load_pool_csv(db: Session, csv_path: Path, replace: bool = False) -> int:
    """Upsert tracks from the pool CSV (build_pool.py / Step 6 output). Returns number of rows loaded."""
    if replace:
        db.query(Track).delete()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        id_col = reader.fieldnames[0]                      # pandas index column (track_id)
        n = 0
        for row in reader:
            tid = int(float(row[id_col]))
            yt = (row.get("youtube_id") or "").strip()
            db.merge(Track(
                track_id=tid,
                title=row.get("title", "") or "",
                artist=row.get("artist", "") or "",
                genre_top=row.get("genre_top", "") or "",
                license=row.get("license", "") or "",
                duration=_f(row, "duration", 180.0),
                acousticness=_f(row, "acousticness"),
                danceability=_f(row, "danceability"),
                energy=_f(row, "energy"),
                instrumentalness=_f(row, "instrumentalness"),
                liveness=_f(row, "liveness"),
                speechiness=_f(row, "speechiness"),
                tempo=_f(row, "tempo", 120.0),
                valence=_f(row, "valence"),
                quad=int(_f(row, "quad", 0)),
                audio_path=row.get("audio_path") or audio_rel_path(tid),
                audio_path=row.get("audio_path") or ("" if yt else audio_rel_path(tid)),
                youtube_id=yt,
                origin=(row.get("origin") or "").strip(),
            ))
            n += 1
    db.commit()
    return n


@dataclass
class Pool:
    ids: np.ndarray            # (n,) track ids
    raw: np.ndarray            # (n, d) raw descriptors (tempo in BPM)
    unit: np.ndarray           # (n, d) 0-1 scaled descriptors
    z: np.ndarray              # (n, d) standardized, for cosine similarity
    index: dict                # track_id -> row

    def rows(self, track_ids):
        return [self.index[t] for t in track_ids if t in self.index]


_POOL: Pool | None = None


def scale_unit(raw: np.ndarray) -> np.ndarray:
    unit = raw.copy()
    t = VECTOR_COLS.index("tempo")
    unit[:, t] = np.clip((raw[:, t] - 60.0) / 140.0, 0, 1)
    return unit


def make_pool(ids, raw) -> Pool:
    ids = np.asarray(ids, dtype=np.int64)
    raw = np.asarray(raw, dtype=np.float64).reshape(len(ids), len(VECTOR_COLS))
    unit = scale_unit(raw)
    mu, sd = (unit.mean(0), unit.std(0) + 1e-6) if len(ids) else (0, 1)
    return Pool(ids=ids, raw=raw, unit=unit, z=(unit - mu) / sd, index={int(t): i for i, t in enumerate(ids)})


def read_pool_csv(csv_path: Path) -> Pool:
    """Offline use (scripts): build the same Pool straight from pool_final.csv, no database needed."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        id_col = reader.fieldnames[0]
        rows = list(reader)
    return make_pool([int(float(r[id_col])) for r in rows],
                     [[_f(r, c, 120.0 if c == "tempo" else 0.0) for c in VECTOR_COLS] for r in rows])


def get_pool(db: Session, refresh: bool = False) -> Pool:
    global _POOL
    if _POOL is None or refresh:
        tracks = db.scalars(select(Track).order_by(Track.track_id)).all()
        _POOL = make_pool([t.track_id for t in tracks], [[getattr(t, c) for c in VECTOR_COLS] for t in tracks])
    return _POOL