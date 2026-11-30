"""Condition B checks on live data: Study 1 transfer (6.3) and rules vs trained need-state model (5.4 / 6.4).

Usage:
  python analysis/train_need_state.py analysis/data/processed/<export-folder>

Part A  Does the Study 1 trigger transfer to live listening?
        AUC / Brier of the LightGBM next-skip probability on live plays (Study 1: AUC 0.885), next-skip rate with
        vs without a skip burst (Study 1: 0.707 vs 0.098), and the fit rating after triggered vs other decisions.
Part B  Can the need state (wind_down / focus / energize / no_change) be predicted from the live features?
        Label = the participant's latest explicit report (pre-session need, updated by mood-chip presses).
        Compares: majority class, the hand-written B rules (replayed on every decision), logistic regression and
        LightGBM, with participant-grouped cross-validation (a participant is never in train and test at once).
        Scaling happens inside each fold.
Writes analysis/outputs/<export-folder>/need_state_report.json + confusion matrices (aggregates only, no rows).
If a model clearly beats the rules on enough participants, it is also saved as need_state_model.joblib
(fit on all data) for the team to decide whether to switch (checklist 6.4). Otherwise: keep the rules and
report that the pilot data were too small / the model was not better.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app" / "backend"))
from empathy_app.pool import VECTOR_COLS, make_pool  # noqa: E402
from empathy_app.recommender import infer_state  # noqa: E402

STATES = ["wind_down", "focus", "energize", "no_change"]
FEATURES = [
    # Study 1 feature set (same definitions)
    "curr_skip_50", "curr_skip_30", "curr_played_pct", "skip_rate_last4", "early_skip_ratio_last4", "skip_burst",
    "mean_played_pct_last4", "session_position", "session_elapsed_sec", "prev_gap_sec", "user_baseline_skip",
    "skip_rate_zscore", "prior_like", "prior_dislike",
    # Study 2 additions
    "repeat_count_last4", "seek_count_last4", "volume_delta_last4", "volume_drops_last4", "hidden_sec_last4",
    "session_minutes", "hour_sin", "hour_cos",
]
MIN_USERS, MIN_ROWS, MARGIN = 8, 200, 0.05

ap = argparse.ArgumentParser()
ap.add_argument("processed_dir", type=Path)
ap.add_argument("--out", type=Path, default=None)
args = ap.parse_args()
out = args.out or ROOT / "analysis" / "outputs" / args.processed_dir.name
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(args.processed_dir / "decisions_features.csv")
d = d[d["n_plays"] > 0].copy()                        # the first decision of a session has no behaviour yet
report = {"export": args.processed_dir.name, "n_decisions": len(d), "n_participants": int(d.user_id.nunique())}
if "SIMULATED" in args.processed_dir.name:
    print("!!! SIMULATED DATA: pipeline test only, these numbers mean nothing !!!\n")
    report["WARNING"] = "simulated data, not study results"

# ======================================================================= Part A: Study 1 transfer
print("=== Part A: Study 1 trigger on live data ===")
a = d.dropna(subset=["skip_prob", "next_skip_50"])
partA = {"n": len(a)}
if len(a) and a.next_skip_50.nunique() == 2:
    partA["auc"] = round(float(roc_auc_score(a.next_skip_50, a.skip_prob)), 3)
    partA["brier"] = round(float(brier_score_loss(a.next_skip_50, a.skip_prob)), 3)
    print(f"Next-skip AUC {partA['auc']} (Study 1: 0.885), Brier {partA['brier']}, n={len(a)}")
else:
    print("Not enough plays with both outcomes for an AUC yet.")
rates = a.groupby("skip_burst")["next_skip_50"].agg(["mean", "size"])
for burst, row in rates.iterrows():
    print(f"Next-skip rate {'with' if burst else 'without'} skip burst: {row['mean']:.3f} (n={int(row['size'])})"
          f"   Study 1: {0.7071 if burst else 0.0982}")
    partA[f"next_skip_rate_burst_{int(burst)}"] = round(float(row["mean"]), 3)
b = d[d.condition == "B"]
if len(b):
    trig = b.groupby(b["triggered"].astype(str).str.lower() == "true")["probe_fit_after"].agg(["mean", "count"])
    partA["b_trigger_rate"] = round(float((b["triggered"].astype(str).str.lower() == "true").mean()), 3)
    print(f"Condition B: triggered at {100 * partA['b_trigger_rate']:.1f}% of boundaries")
    for t, row in trig.iterrows():
        print(f"  fit rating after {'triggered' if t else 'non-triggered'} decisions: {row['mean']:.2f} (n={int(row['count'])})")
report["part_a_transfer"] = partA

# ======================================================================= Part B: need-state model
print("\n=== Part B: predicting the need state ===")
d = d.dropna(subset=["label_need"])
X = d[FEATURES].astype(float).fillna(0).values
y = d["label_need"].values
groups = d["user_id"].values
n_users = len(set(groups))
print(f"{len(d)} decisions, {n_users} participants. Label distribution: "
      + ", ".join(f"{k}={v}" for k, v in pd.Series(y).value_counts().items()))

# Rules: replay the exact Condition B logic on every decision (not only the B sessions)
tr = pd.read_csv(args.processed_dir / "tracks.csv")
pool = make_pool(tr["track_id"], tr[VECTOR_COLS].values)
def rules_predict(row):
    feats = row.to_dict()
    feats["window_skipped_ids"] = json.loads(row["window_skipped_ids"]) if isinstance(row["window_skipped_ids"], str) else []
    p = row["skip_prob"] if pd.notna(row["skip_prob"]) else None
    return infer_state(feats, p, pool)[2]
rules = d.apply(rules_predict, axis=1).values


def scores(y_true, y_pred):
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=STATES, average="macro", zero_division=0)), 3)}


results = {"majority": scores(y, np.full(len(y), pd.Series(y).mode()[0])), "rules": scores(y, rules)}
cms = {"rules": confusion_matrix(y, rules, labels=STATES)}

models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))}
try:
    from lightgbm import LGBMClassifier
    models["lightgbm"] = lambda: LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                               min_child_samples=10, class_weight="balanced", random_state=42, verbose=-1)
except ImportError:
    pass

k = min(5, n_users)
if k >= 2:
    for name, make in models.items():
        pred = np.empty(len(y), dtype=object)
        for tr_i, te_i in GroupKFold(n_splits=k).split(X, y, groups):
            if len(set(y[tr_i])) < 2:
                pred[te_i] = y[tr_i][0]
                continue
            m = make().fit(X[tr_i], y[tr_i])
            pred[te_i] = m.predict(X[te_i])
        results[name] = scores(y, pred)
        cms[name] = confusion_matrix(y, pred, labels=STATES)

print(f"\n{'method':<10} {'accuracy':>9} {'macro-F1':>9}   (participant-grouped {k}-fold CV for trained models)")
for name, r in results.items():
    print(f"{name:<10} {r['accuracy']:>9} {r['macro_f1']:>9}")
for name, cm in cms.items():
    pd.DataFrame(cm, index=[f"true_{s}" for s in STATES], columns=[f"pred_{s}" for s in STATES]) \
        .to_csv(out / f"confusion_{name}.csv")

trained = {n: r for n, r in results.items() if n in models}
best = max(trained, key=lambda n: trained[n]["macro_f1"]) if trained else None
if n_users < MIN_USERS or len(d) < MIN_ROWS:
    verdict = (f"KEEP RULES: too little data ({n_users} participants, {len(d)} decisions; need >= {MIN_USERS} and "
               f">= {MIN_ROWS}). Report the rules as the inference method and this as a limitation.")
elif best and trained[best]["macro_f1"] >= results["rules"]["macro_f1"] + MARGIN:
    final = models[best]().fit(X, y)
    import joblib
    joblib.dump({"model": final, "features": FEATURES, "classes": STATES, "cv": trained[best]}, out / "need_state_model.joblib")
    verdict = (f"MODEL BETTER: {best} macro-F1 {trained[best]['macro_f1']} vs rules {results['rules']['macro_f1']}. "
               f"Saved need_state_model.joblib. Team decision (6.4) whether to switch before freezing the system.")
else:
    verdict = "KEEP RULES: no trained model beat the rules by at least " f"{MARGIN} macro-F1."
print("\n" + verdict)
report.update({"part_b_need_state": results, "cv_folds": k, "verdict": verdict, "features": FEATURES})
(out / "need_state_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nWrote {out}")
