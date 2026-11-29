"""Runtime settings (environment variables) and study settings (study_config.json).

Environment variables (all optional for local development):
  DATABASE_URL     SQLAlchemy URL. Default: sqlite:///<backend>/data/empathy.db
                   MySQL example: mysql+pymysql://user:pass@localhost/empathy
  POOL_CSV         Track metadata CSV (pool_final.csv from the FMA guide, or the dev pool).
  AUDIO_DIR        Folder with <sub>/<track_id>.mp3 files. FastAPI serves it at /audio
                   when SERVE_AUDIO=1 (dev). In production Nginx serves /audio directly.
  AUDIO_BASE_URL   URL prefix the browser uses for audio. Default: /audio
  AUDIO_EXT        File extension of audio files. Default: mp3 (dev pool uses wav)
  SEED_CONFIG      Study 1 hand-off rules (study2_seed_config.json).
  STUDY1_MODEL     Optional LightGBM bundle (lgbm_study1.joblib) used for trigger confidence.
  ADMIN_TOKEN      Token for /api/admin/* (export, monitoring). Admin API is off if unset.
  SERVE_FRONTEND   1 = FastAPI serves app/frontend at / (dev). Default 1.
"""
import json
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent.parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(BACKEND_DIR / 'data' / 'empathy.db').as_posix()}")
POOL_CSV = Path(os.getenv("POOL_CSV", BACKEND_DIR / "data" / "pool_final.csv"))
AUDIO_DIR = Path(os.getenv("AUDIO_DIR", "/srv/audio"))
AUDIO_BASE_URL = os.getenv("AUDIO_BASE_URL", "/audio").rstrip("/")
AUDIO_EXT = os.getenv("AUDIO_EXT", "mp3")
SERVE_AUDIO = os.getenv("SERVE_AUDIO", "0") == "1"
SERVE_FRONTEND = os.getenv("SERVE_FRONTEND", "1") == "1"
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")

SEED_CONFIG = Path(os.getenv("SEED_CONFIG", REPO_DIR / "mismatch_detection" / "outputs" / "study2_seed_config.json"))
STUDY1_MODEL = Path(os.getenv("STUDY1_MODEL", REPO_DIR / "mismatch_detection" / "outputs" / "models" / "lgbm_study1.joblib"))
STUDY_CONFIG = Path(os.getenv("STUDY_CONFIG", BACKEND_DIR / "study_config.json"))


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


STUDY = _load_json(STUDY_CONFIG)
SEED = _load_json(SEED_CONFIG)["recommended_condition_b_rules"] if SEED_CONFIG.exists() else {
    # Fallback copy of the Study 1 hand-off values, used only if the JSON is missing.
    "rolling_window_tracks": 4,
    "skip_burst_min_skips": 2,
    "skip_threshold_played_pct": 50,
    "early_skip_threshold_played_pct": 30,
    "zscore_elevated_threshold": 1.0,
    "confidence_cutoff": 0.6,
    "act_only_at_track_boundary": True,
}
GLOBAL_BASELINE_SKIP = 0.3589  # Study 1 base next-skip (<50%) rate, used as the cold-start baseline
