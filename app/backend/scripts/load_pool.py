"""Load (or reload) the track pool CSV into the database.

Usage (from app/backend):
  python scripts/load_pool.py ~/data/pool_final.csv            # add/update tracks
  python scripts/load_pool.py ~/data/pool_final.csv --replace  # replace the whole pool (only before any session!)
The app also loads POOL_CSV automatically on first start if the tracks table is empty.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select  # noqa: E402

from empathy_app.db import SessionLocal, init_db  # noqa: E402
from empathy_app.models import Play  # noqa: E402
from empathy_app.pool import load_pool_csv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("csv", type=Path)
ap.add_argument("--replace", action="store_true")
args = ap.parse_args()

init_db()
with SessionLocal() as db:
    if args.replace and db.scalar(select(func.count()).select_from(Play)):
        sys.exit("Refusing --replace: plays already reference the current pool.")
    n = load_pool_csv(db, args.csv, replace=args.replace)
print(f"Loaded {n} tracks from {args.csv}. Restart the API so it rebuilds the in-memory pool.")
