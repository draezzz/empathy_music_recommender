# Attune: Empathic Music Recommendation

EMPATHY term project, Group 7, De La Salle University, Term 1 A.Y. 2026–2027.

**Team:** Alexa Sophia Canaria, Iain Draezen Guillermo, Israel Lim, John Lloyd Sunga
**Instructor:** Ms. Jocelyn Cu

## Project overview

Music recommenders usually pick songs from a listener's taste, but people also use music to change how they feel, and that need can shift during a session. We asked whether a recommender can **infer** this need from passive listening behaviour (mainly skips) instead of asking for it.

- **RQ1.** Do recommendations based on an inferred need fit listeners better than taste-based ones?
- **RQ2.** How do they compare with explicit mood selection?
- **RQ3.** Which passive signals best indicate a need for change?

The work has two parts:

1. **Study 1: offline signal validation.** On 11.9 million track transitions from 2,500 Yambda-50M users, we built 15 skip, session and user-baseline features and compared logistic regression, random forest and LightGBM for predicting the next skip (5-fold cross-validation grouped by user). LightGBM reached ROC-AUC 0.885. Its model and thresholds drive Condition B in Study 2.
2. **Study 2: within-subjects user study.** Attune is our web music player. Eight participants each completed three listening sessions of about 13 minutes, one per condition: **A** taste only, **B** inferred need (from skips, volume and time of day), **C** explicit mood. Sessions were compared with Friedman and Wilcoxon tests, and logged behaviour was related to ratings with Spearman correlations.

Main result: skips carry real information (Study 1), but in Study 2 no condition differed significantly. B changed the music in only 3 of 8 sessions, and those sessions were rated lower. The full write-up is in the technical report.

## Submission contents

| Folder or file | What it is | Requirement it covers |
|---|---|---|
| [mismatch_detection/](mismatch_detection/) | **Study 1.** Scripts `src/01`–`06` (inspect data, rebuild sessions, build features, train and evaluate, ablation and SHAP, 30% threshold check and hand-off to Study 2). Step-by-step guide: [mismatch_detection_using_yambda50m_guide.md](mismatch_detection/mismatch_detection_using_yambda50m_guide.md) | B. Computational experiments |
| [mismatch_detection/outputs/](mismatch_detection/outputs/) | Study 1 results: model comparison, feature ablation, SHAP importance and figures, trigger thresholds, 30% sensitivity check, the trained LightGBM model (`models/lgbm_study1.joblib`) and the Condition B settings handed to Study 2 (`study2_seed_config.json`) | B. Results, trained model |
| [app/](app/) | **Study 2 prototype (Attune).** FastAPI + SQLite back end, plain HTML/CSS/JS player, conditions A/B/C, event logging, questionnaires, Azure deployment files, automated tests. See [app/README.md](app/README.md) | A. System prototype |
| [app/backend/study_config.json](app/backend/study_config.json) | Every study setting in one file: consent text, questionnaire wording, Latin square, need-state targets, ranking weights | A. Configuration, D. Instruments |
| [STUDY_MATERIALS.md](STUDY_MATERIALS.md) | The consent text, procedure, all questions and rating scales, conditions and exclusion rules, in readable form | D. Protocol and questionnaires |
| [analysis/](analysis/) | Study 2 data pipeline: export from the server, cleaning and exclusions (`prepare_study2.py`), and an exploratory check of Condition B on live data (`train_need_state.py`). See [analysis/README.md](analysis/README.md) | D. Data collection and preparation scripts |
| [dataAnalysis/](dataAnalysis/) | Study 2 statistics: `part4_analysis.py` produces every number, table and figure in the paper's Results. Anonymized summary tables in `tables/` and `paper_tables/`, figures in `figures/`. See [dataAnalysis/README.md](dataAnalysis/README.md) | D. Statistical analysis, anonymized results |
| [fma_audioTracks_download_setup_guide.md](fma_audioTracks_download_setup_guide.md) | An earlier Creative Commons song pool (FMA). **Not used in the final study**, because participants did not recognise the songs. Kept because the app still supports it | – |

## Tools and dependencies

| | |
|---|---|
| Languages | Python 3.10+ (tested on 3.14), JavaScript (ES modules, no build step), HTML, CSS |
| Study 1 | pandas, NumPy, PyArrow, scikit-learn, LightGBM, SHAP, matplotlib, seaborn, joblib, huggingface_hub |
| App back end | FastAPI, Uvicorn, SQLAlchemy, SQLite, Pydantic, NumPy; LightGBM, scikit-learn, pandas and joblib to load the Study 1 model. Pinned in [app/backend/requirements.txt](app/backend/requirements.txt) |
| App front end | Plain HTML/CSS/JS, YouTube IFrame Player API |
| Analysis | pandas, SciPy, seaborn, openpyxl ([dataAnalysis/](dataAnalysis/)); see also [analysis/requirements.txt](analysis/requirements.txt) |
| Deployment | Azure virtual machine (Ubuntu), nginx, systemd ([app/deploy/](app/deploy/)) |
| Tests | pytest, httpx |

### Third-party datasets, APIs and code

Everything below is used, not created, by our team. All code in this repository was written for this project.

- **Yambda-50M** (Ploshkin et al., 2025), https://huggingface.co/datasets/yandex/yambda. Study 1 only. Not included: the scripts download it.
- **Top Spotify Songs in 73 Countries (Daily Updated)** by Rathnayake (Kaggle), plus Kaggle's *Spotify Tracks Dataset*: song lists and Spotify audio features used to build the Study 2 song pool.
- **YouTube IFrame Player API** (playback) and **YouTube Data API v3** with `ytmusicapi` (matching songs to videos when building the pool).
- **LightGBM** (Ke et al., 2017) and **SHAP** (Lundberg & Lee, 2017).
- **FMA** (Defferrard et al., 2017): only for the unused earlier pool.

## Setup and execution

**1. Run the prototype locally** (about 5 minutes, no real songs needed). Full instructions in [app/README.md](app/README.md#run-locally-no-fma-audio-needed).

```powershell
cd app/backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/make_dev_pool.py
$env:POOL_CSV="data/dev_pool.csv"; $env:AUDIO_DIR="data/dev_audio"; $env:AUDIO_EXT="wav"; $env:SERVE_AUDIO="1"; $env:ADMIN_TOKEN="dev"
uvicorn empathy_app.main:app --reload
```

Open http://localhost:8000. Add `?pilot=1` to the address to choose the condition yourself. Run the tests with `python -m pytest -q`.

The study itself ran at https://attune-study.eastasia.cloudapp.azure.com with about 2,000 familiar songs streamed from YouTube. That pool is not included because it is built from Kaggle data with a YouTube API key; rebuild it with `scripts/build_chart_pool.py` and `scripts/build_pop_pool.py` as described in [app/README.md](app/README.md#familiar-songs-pool-western--opm-via-youtube).

**2. Reproduce Study 1.** Follow [the guide](mismatch_detection/mismatch_detection_using_yambda50m_guide.md): install the packages in Step 0, then run `python src/01_inspect.py` through `python src/06_sensitivity_and_handoff.py` from `mismatch_detection/`. Step 1 downloads Yambda-50M from Hugging Face. The full run needs several GB of disk space (see the guide's storage budget).

**3. Study 2 analysis.**

```powershell
python analysis/export_from_server.py <server-url>              # needs the admin token
python analysis/prepare_study2.py analysis/data/raw/<export>   # cleaning and exclusions
python dataAnalysis/part4_analysis.py                          # statistics, tables, figures
```

The raw participant data is **not included** (privacy, see below), so steps 1–2 need server access and step 3 needs the team's responses file. The outputs of step 3 are committed, so the results can be checked without running it. To try the pipeline without real data, `app/backend/scripts/simulate_participants.py` generates fake participants ([analysis/README.md](analysis/README.md#dry-run-before-the-pilot-simulated-data)).

## Expected outputs

- **Prototype:** the consent screen, an anonymous participant ID, song ratings, then three sessions with a pre-session check-in, a player with an "Up next" queue, a fit check every four songs, and a post-session questionnaire. Every recommendation decision is stored with its features, model probability and reason. `/health` shows the number of songs and whether the Study 1 model loaded.
- **Study 1:** `mismatch_detection/outputs/study1_model_comparison.csv` (LightGBM ROC-AUC 0.885, random forest 0.883, logistic regression 0.876), `study1_ablation.csv`, `study1_shap_importance.csv` and SHAP figures, `study1_trigger_thresholds.csv`, `study1_sensitivity_30pct.csv`, `study2_seed_config.json`.
- **Study 2:** `dataAnalysis/paper_tables/` (the tables in the paper), `dataAnalysis/tables/` (means, Friedman, Wilcoxon, Spearman, mood change, skips) and `dataAnalysis/figures/` (the paper's figures plus four extra figures marked as not in the paper).

## Known limitations

- **Small study.** 20 people joined and 8 completed all three sessions, giving about 23% power for a medium effect. Condition orders ended up unbalanced (BCA 4, ABC 3, CAB 1) because accounts that did not finish still used up Latin-square slots.
- **Condition B rarely acted.** It needs a burst of skips, sessions were short (median 5 songs), and the per-participant skip baseline had little history. B's direction rules have no confidence check.
- **Participant data is not included.** The raw export and the responses spreadsheet contain per-person session data, so only aggregate tables and figures are committed. The scripts cannot be re-run on the real data without them.
- **The song pool is not included** and needs a YouTube Data API key to rebuild. Spotify no longer serves audio features to new apps, so the pool relies on the Kaggle datasets above.
- **YouTube playback** can show ads and some videos are region-blocked; the app logs these and skips to the next song. Embeds do not play on a bare IP address, so the app must be served from a hostname or `localhost`.
- **Time of day** could not be tested in Study 1, because Yambda's timestamps are anonymized.
- `analysis/train_need_state.py` (a learned need-state model compared with B's rules) is exploratory and its results are **not** reported in the paper.

## Research ethics and data privacy

Participants gave informed consent (18+) before any data was collected, were identified only by a random ID, and could withdraw or request deletion. No names, emails, microphone, camera or location data were collected. The database, exports and responses spreadsheet are excluded by `.gitignore` and are kept in the team's private storage. No API keys or passwords are stored in this repository: deployment secrets live in `/etc/empathy.env` on the server ([template](app/deploy/empathy.env.example)).

## Use of generative AI

In line with the course GenAI policy, we used **Claude** (Anthropic), mainly through Claude Code, to help write and debug the app, the Study 1 scripts and the analysis scripts, to check reported numbers against the outputs, and to edit text. We used **Gemini** (Google) for early planning, dataset preparation and proofreading. The research questions, study design, recruitment, data collection and interpretation are our own, and we reviewed and tested all AI-assisted code and text. See the declaration in the technical report.
