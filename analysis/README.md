# Study 2 analysis

Scripts that turn the study server's data into analysis-ready tables, and that check Condition B on live data.
**Participant data never goes in the repo.** `analysis/data/` is git-ignored. Only aggregate outputs
(reports and figures) may be committed, and only for real exports.

```
analysis/
├── export_from_server.py   download all tables as CSV from the server (admin token)
├── prepare_study2.py       5.1  clean + exclusions + DVs + one-hot -> data/processed/<export>/
├── train_need_state.py     5.4 / 6.3 / 6.4  Study 1 transfer check, rules vs trained need-state model
├── requirements.txt
├── data/                   (git-ignored) raw/<export>/*.csv, processed/<export>/*.csv
└── outputs/<export>/       reports, confusion matrices (models *.joblib are git-ignored)
```

Setup: the backend venv already has everything (`app/backend/.venv`), or `pip install -r analysis/requirements.txt`.

## Workflow

```powershell
# 1. Download (token = ADMIN_TOKEN in /etc/empathy.env on the VM)
$env:EMPATHY_ADMIN_TOKEN="..."
python analysis/export_from_server.py http://20.189.96.182

# 2. Clean (pilot participants are excluded unless --include-pilot; use it for the pilot itself)
python analysis/prepare_study2.py analysis/data/raw/<export-folder> --include-pilot

# 3. Condition B checks (after the pilot, checklist 6.3 / 6.4)
python analysis/train_need_state.py analysis/data/processed/<export-folder>
```

### What `prepare_study2.py` produces

| File | One row per | Use |
|---|---|---|
| `sessions_clean.csv` | participant × condition | **Phase 8 statistics.** DVs `dv_fit`, `dv_empathy`, `dv_satisfaction`, `dv_effort` (higher = more effort), `dv_willingness`, `dv_unobtrusiveness` (could stay focused on their activity), `dv_overall_positive` (effort reverse-coded), `probe_fit_mean`, pre/post valence-arousal and their change, skip rates, `control_actions_per_track` (effort from logs), `order_position` (order effects), one-hot `cond_*`, `act_*`, `ctx_*`, `pre_need_*` |
| `plays_clean.csv` | track played | per-track behaviour + the decision that chose it + the fit rating that followed |
| `probes_clean.csv` | fit probe | in-session fit ratings |
| `decisions_features.csv` | recommender decision | live features + labels for `train_need_state.py` |
| `exclusions.csv`, `quality_report.txt` | – | every exclusion with its reason; data-quality flags to check daily (7.7) |

Exclusions are never silent: pilot participants, abandoned or unfinished sessions, sessions with fewer than 3 finished tracks (`--min-plays`).

### What `train_need_state.py` answers

- **Part A: does the Study 1 trigger transfer?** It reports the live AUC of the Study 1 next-skip model (Study 1: 0.885), the next-skip rate with and without a skip burst (Study 1: 0.707 vs 0.098), and the fit rating after triggered decisions. If live AUC drops a lot, the threshold or confidence cut-off needs retuning (6.3).
- **Part B: rules or model?** The need-state label is the participant's latest explicit report: the pre-session need, updated by mood-chip presses. Part B compares the majority class, the hand-written B rules (replayed on every decision), logistic regression and LightGBM. Models use participant-grouped CV, so a participant is never in both train and test. The verdict is "keep rules" when there are fewer than 8 participants or 200 decisions, or when no model beats the rules by at least 0.05 macro-F1. Otherwise it saves `need_state_model.joblib` for the team to decide on (6.4). Switching the app to the model is a code change; freeze the system afterwards (6.6).

## Dry run before the pilot (simulated data)

```powershell
cd app/backend
python scripts/simulate_participants.py --n 24      # FAKE participants -> analysis/data/raw/SIMULATED_24p
cd ../..
python analysis/prepare_study2.py analysis/data/raw/SIMULATED_24p
python analysis/train_need_state.py analysis/data/processed/SIMULATED_24p
```

Simulated output only tests the scripts. **Never report it.** The scripts print a warning and the folders are git-ignored.
