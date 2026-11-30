"""Download every table from the study server as CSV (uses the admin API).

Usage:
  set EMPATHY_ADMIN_TOKEN=...            (PowerShell: $env:EMPATHY_ADMIN_TOKEN="...")
  python analysis/export_from_server.py http://20.189.96.182
Writes analysis/data/raw/<YYYY-MM-DD_HHMM>/<table>.csv  (git-ignored: participant data never goes in the repo)
"""
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

TABLES = ["users", "sessions", "plays", "events", "decisions", "self_reports", "ratings", "tracks"]

if len(sys.argv) != 2:
    sys.exit(__doc__)
base = sys.argv[1].rstrip("/")
token = os.getenv("EMPATHY_ADMIN_TOKEN")
if not token:
    sys.exit("Set EMPATHY_ADMIN_TOKEN first (the ADMIN_TOKEN from /etc/empathy.env on the VM).")

out = Path(__file__).resolve().parent / "data" / "raw" / datetime.now().strftime("%Y-%m-%d_%H%M")
out.mkdir(parents=True, exist_ok=True)
for t in TABLES:
    req = urllib.request.Request(f"{base}/api/admin/export/{t}.csv", headers={"X-Admin-Token": token})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    (out / f"{t}.csv").write_bytes(data)
    n_rows = data.count(b"\n") - 1
    print(f"{t:<13} {n_rows:>7} rows")
print(f"\nSaved to {out}\nNext: python analysis/prepare_study2.py {out}")
