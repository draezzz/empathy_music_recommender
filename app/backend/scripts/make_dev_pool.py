"""Create a synthetic development pool so the app runs end to end without the FMA audio.

Writes  app/backend/data/dev_pool.csv          (same columns as pool_final.csv)
        app/backend/data/dev_audio/<sub>/<id>.wav  (short generated tones; energy -> loudness/pulse rate,
                                                    valence -> major vs minor chord, tempo -> pulse tempo)
Usage:  python scripts/make_dev_pool.py [--n 80] [--seconds 45]
Never use the dev pool for the study: the tracks are placeholders, not music.
"""
import argparse
import csv
import wave
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent
SR = 8000

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=80)
ap.add_argument("--seconds", type=int, default=45)
args = ap.parse_args()

rng = np.random.default_rng(42)
out_csv = BACKEND / "data" / "dev_pool.csv"
audio_root = BACKEND / "data" / "dev_audio"
audio_root.mkdir(parents=True, exist_ok=True)

GENRES = ["Electronic", "Folk", "Rock", "Instrumental", "Hip-Hop", "Pop", "Classical", "Ambient"]
rows = []
for i in range(args.n):
    tid = 900000 + i
    energy, valence = rng.uniform(0.05, 0.95, 2)
    acoustic = float(np.clip(1 - energy + rng.normal(0, 0.15), 0, 1))
    tempo = float(np.clip(70 + energy * 90 + rng.normal(0, 10), 60, 190))
    row = {
        "track_id": tid,
        "acousticness": round(acoustic, 3),
        "danceability": round(float(np.clip(0.3 * energy + 0.5 * valence + rng.normal(0, 0.1), 0, 1)), 3),
        "energy": round(float(energy), 3),
        "instrumentalness": round(float(rng.uniform(0, 1)), 3),
        "liveness": round(float(rng.uniform(0, 0.4)), 3),
        "speechiness": round(float(rng.uniform(0, 0.2)), 3),
        "tempo": round(tempo, 1),
        "valence": round(float(valence), 3),
        "duration": args.seconds,
        "license": "Dev placeholder (generated tone)",
        "genre_top": GENRES[i % len(GENRES)],
        "title": f"Dev tone {i + 1:02d}",
        "artist": "Synthetic",
        "quad": int(energy > 0.5) * 2 + int(valence > 0.5),
    }
    rows.append(row)

    # --- synthesize audio
    t = np.arange(args.seconds * SR) / SR
    root = 196.0 * 2 ** (rng.integers(0, 8) / 12)
    third = 2 ** (4 / 12) if valence > 0.5 else 2 ** (3 / 12)       # major vs minor
    chord = sum(np.sin(2 * np.pi * root * r * t) for r in (1, third, 1.5))
    beat = 0.5 + 0.5 * (np.sin(2 * np.pi * (tempo / 60) * t) > (0.6 - energy)).astype(float)
    sig = chord / 3 * (0.25 + 0.75 * energy) * (beat if energy > 0.35 else 1)
    fade = np.minimum(1, np.minimum(t / 1.5, (args.seconds - t) / 1.5))
    pcm = np.clip(128 + 100 * sig * fade, 0, 255).astype(np.uint8)
    s = f"{tid:06d}"
    p = audio_root / s[:3] / f"{s}.wav"
    p.parent.mkdir(exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(1); w.setframerate(SR)
        w.writeframes(pcm.tobytes())

with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"Wrote {len(rows)} tracks -> {out_csv}\nAudio -> {audio_root}")
