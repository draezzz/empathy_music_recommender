"""Phase 5 tests: per-context baseline, pool coverage check, and the analysis pipeline on simulated data."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND.parent.parent
PY = sys.executable


def test_hour_context_wraps_midnight():
    from empathy_app.baseline import hour_context
    assert [hour_context(h) for h in (0, 4.99, 5, 12, 17, 21.9, 22, 23.5)] == \
        ["night", "night", "morning", "afternoon", "evening", "evening", "night", "night"]


def test_context_baseline_update_and_shrinkage():
    from empathy_app.baseline import get_baseline, update_baseline
    u = SimpleNamespace(baseline_skip=0.36, baseline_n_sessions=0, baseline_by_context=None)
    assert get_baseline(u, 23) == (0.36, "night", 0)                  # cold start: overall baseline
    update_baseline(u, 0.9, n_plays=2, hour=23)                       # too few plays -> ignored
    assert u.baseline_n_sessions == 0
    update_baseline(u, 0.1, n_plays=8, hour=9)                        # calm morning session
    update_baseline(u, 0.9, n_plays=8, hour=23)                       # skip-heavy night session
    ctx_table = json.loads(u.baseline_by_context)
    night = ctx_table["night"]
    assert night["n"] == 1 and u.baseline_n_sessions == 2
    b, ctx, n = get_baseline(u, 1)
    assert ctx == "night" and n == 1
    assert u.baseline_skip < b < night["p"]                           # shrunk toward the overall baseline
    assert get_baseline(u, 15) == (u.baseline_skip, "afternoon", 0)   # unseen context -> overall baseline


def test_pool_coverage_script():
    pool = BACKEND / "data" / "dev_pool.csv"
    if not pool.exists():
        subprocess.run([PY, str(BACKEND / "scripts" / "make_dev_pool.py")], check=True)
    ok = subprocess.run([PY, str(BACKEND / "scripts" / "check_pool_coverage.py"), str(pool), "--min-good", "5"],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "wind_down" in ok.stdout and "Overlap" in ok.stdout
    low = subprocess.run([PY, str(BACKEND / "scripts" / "check_pool_coverage.py"), str(pool), "--min-good", "999"],
                         capture_output=True, text=True)
    assert low.returncode == 1 and "ACTION NEEDED" in low.stdout


def test_analysis_pipeline_on_simulated_data(tmp_path):
    raw, proc, outs = tmp_path / "SIMULATED_raw", tmp_path / "SIMULATED_proc", tmp_path / "SIMULATED_out"
    run = lambda *a: subprocess.run([PY, *map(str, a)], capture_output=True, text=True, cwd=ROOT)  # noqa: E731
    r = run(BACKEND / "scripts" / "simulate_participants.py", "--n", "3", "--out", raw)
    assert r.returncode == 0, r.stderr[-2000:]
    r = run(ROOT / "analysis" / "prepare_study2.py", raw, "--out", proc)
    assert r.returncode == 0, r.stderr[-2000:]
    import pandas as pd
    s = pd.read_csv(proc / "sessions_clean.csv")
    assert len(s) == 9 and set(s.condition) == {"A", "B", "C"}
    assert {"dv_fit", "dv_empathy", "dv_effort", "probe_fit_mean", "cond_b", "ctx_night"} <= set(s.columns) or \
           {"dv_fit", "dv_empathy", "dv_effort", "probe_fit_mean", "cond_b"} <= set(s.columns)
    d = pd.read_csv(proc / "decisions_features.csv")
    assert d.label_need.notna().all() and set(d.label_need) <= {"wind_down", "focus", "energize", "no_change"}
    r = run(ROOT / "analysis" / "train_need_state.py", proc, "--out", outs)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((outs / "need_state_report.json").read_text())
    assert rep["verdict"].startswith("KEEP RULES: too little data")   # 3 participants is below the minimum
    assert "rules" in rep["part_b_need_state"]
