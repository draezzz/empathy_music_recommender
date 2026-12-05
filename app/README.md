# Attune: Study 2 prototype (Phase 4)

Participants see the app as **Attune** (logo: `frontend/img/logo-mark.svg` white mark, `frontend/img/app-icon.svg` icon/favicon); EMPATHY remains the project name.

A music player web app for the within-subject study. Each participant goes through **consent → anonymous ID → onboarding ratings → 3 listening sessions** (one per condition, Latin-square order). Each session runs **pre-session self-report → ~13 min of listening with fit probes every 4 tracks → post-session questionnaire**.

| Condition | How the next songs are chosen |
| --- | --- |
| **A** History/taste | Item-kNN over Echonest descriptors from onboarding likes and tracks completed in-session |
| **B** Inferred state | Study 1 seed rules (skip burst in last 4, z-score, LightGBM confidence ≥ 0.6) decide *whether* to act. Skipped-track energy, volume moves and hour of day decide *where* to steer (wind_down / focus / energize). Below the trigger it behaves like A. |
| **C** Explicit mood | The need state picked before the session, changeable with the one-tap mood chip |

After the last session, the thank-you screen shows **"Your music"**: up to 10 songs the participant enjoyed (played ≥ 80 % or rated ≥ 4 on the fit probe) and 5 new taste-based picks they have never heard. Each has a play button. It is locked until all sessions are done, so it cannot influence any condition. Pilots can preview it from the home screen.

The "Up Next" queue is only recomputed at track boundaries. Each boundary stores a row in `decisions` with the full live feature vector, the model probability, whether B triggered, and the reason.

```
app/
├── backend/
│   ├── empathy_app/
│   │   ├── main.py          API routes (participants, sessions, events, admin export)
│   │   ├── models.py        DB tables (see "Data recorded" below)
│   │   ├── features.py      live features over the last 4 plays (same definitions as Study 1 03_build_features.py)
│   │   ├── recommender.py   conditions A/B/C, ranking, MMR, decision log
│   │   ├── pool.py          loads pool_final.csv, feature matrix
│   │   └── config.py        env vars + paths
│   ├── study_config.json    ALL study wording and thresholds (questions, need-state targets, lambda, Latin square…)
│   ├── scripts/             build_pop_pool.py (familiar songs via YouTube), make_dev_pool.py (synthetic test pool), load_pool.py
│   ├── tests/               test_flow.py (end-to-end API), test_youtube_pool.py, test_phase5.py
│   ├── scripts/             make_dev_pool.py (synthetic test pool), load_pool.py
│   ├── tests/test_flow.py   end-to-end API test
│   └── requirements.txt
├── frontend/                plain HTML/CSS/JS (ES modules, no build step), served by FastAPI
│   └── js/  app.js (screens) · player.js (metrics over <audio> or YouTube) · yt-audio.js (YouTube embed as an <audio>-like object) · logger.js · api.js
│   └── js/  app.js (screens) · player.js (HTML5 audio + metrics) · logger.js (event log) · api.js
└── deploy/                  nginx, systemd and env templates for the Azure VM
```

## Run locally (no FMA audio needed)

```bash
cd app/backend
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/make_dev_pool.py    # 80 synthetic tone "tracks" in data/ (git-ignored)
```

Windows PowerShell:

```powershell
$env:POOL_CSV="data/dev_pool.csv"; $env:AUDIO_DIR="data/dev_audio"; $env:AUDIO_EXT="wav"; $env:SERVE_AUDIO="1"; $env:ADMIN_TOKEN="dev"
uvicorn empathy_app.main:app --reload
```

macOS/Linux:

```bash
POOL_CSV=data/dev_pool.csv AUDIO_DIR=data/dev_audio AUDIO_EXT=wav SERVE_AUDIO=1 ADMIN_TOKEN=dev uvicorn empathy_app.main:app --reload
```

Open http://127.0.0.1:8000. Useful extras:
Open http://localhost:8000. Use `localhost` rather than `127.0.0.1`, because YouTube embeds do not play on IP origins. Useful extras:

- http://127.0.0.1:8000/?pilot=1 creates a **pilot** participant. Pilot participants can choose the condition on the home screen and are balanced separately from real participants.
- http://localhost:8000/?pilot=1 creates a **pilot** participant. Pilot participants can choose the condition on the home screen and are balanced separately from real participants.
- http://127.0.0.1:8000/docs is the interactive API docs.
- http://127.0.0.1:8000/health shows the track count and whether the Study 1 model loaded.
- `python -m pytest -q` runs the end-to-end test: 3 sessions, a B trigger, the C mood chip, probes, export, retries.
- To start over as a new participant, clear the site's localStorage (DevTools → Application) or use a private window. Delete `data/empathy.db` to reset the database.

If you have the real audio locally (FMA guide Step 9), set `POOL_CSV=<path>/pool_final.csv AUDIO_DIR=<path>/audio SERVE_AUDIO=1` and leave out `AUDIO_EXT`. Run this on a **fresh** database, because the pool loads automatically only when the tracks table is empty.

## Familiar-songs pool: Western + OPM via YouTube

The FMA tracks are Creative Commons but unknown to participants. The study pool is now **well-known songs, about 70 % Western and 30 % OPM**. Copyrighted songs cannot be self-hosted, so each track has a `youtube_id` and the browser streams it with the **YouTube IFrame player** (`frontend/js/yt-audio.js`). The recommender is unchanged: it still uses only the 7 audio descriptors, now taken from Spotify's audio features. These are the successor of the Echonest features FMA used, with the same definitions and 0–1 scales. Yambda and Study 1 are not affected.

**Build the pool** (`scripts/build_pop_pool.py`, see its docstring for all options):

1. Download CSVs that already contain Spotify audio features. The Spotify API no longer serves these to new apps. Good sources:
   - Kaggle *Spotify Tracks Dataset*: Western songs, with popularity and genre.
   - Kaggle *Top Spotify Songs in 73 Countries*: its `country == PH` rows mark songs familiar in the Philippines.
   - Kaggle *Spotify 1.2M+ Songs*: broad OPM coverage.
2. Get a YouTube Data API key (Google Cloud console → enable *YouTube Data API v3* → API key). It is used to check that every video is embeddable, public and playable in the Philippines.
3. Run:

```powershell
pip install ytmusicapi requests
$env:YOUTUBE_API_KEY="AIzaSyA0_wc2Qp9dEAs1TKB4h10iIAdmoPZ2828"
python scripts/build_pop_pool.py --source <dataset.csv> --source <universal_top_spotify_songs.csv> --source <tracks_features.csv> --out data/pool_final.csv
python scripts/check_pool_coverage.py data/pool_final.csv
python scripts/load_pool.py data/pool_final.csv --replace      # only before any real session
```

What the builder does:

- **OPM vs Western.** A song counts as OPM if one of its artists is on the built-in OPM artist list. Extend the list with `--opm-artists file.txt`.
- **Filters.** Songs must be 2–6 min long, not spoken word, and not explicit unless you pass `--allow-explicit`. They must also be popular enough (`--min-pop`).
- **Instrumental reserve.** About 12 % of the pool is held for instrumental tracks (`--instrumental-share`). Without them the *focus* need state, which requires instrumentalness ≥ 0.6, would have almost no candidates among popular vocal songs.
- **YouTube matching.** Songs are matched on YouTube Music: official audio uploads, with title, artist and duration (±10 s) checked. Results are cached in `data/yt_cache.json`, so reruns are cheap.
- **Check before the pilot.** Spot-check about 30 rows by opening `https://youtu.be/<youtube_id>`.

**YouTube-specific notes:**

- **Serve the app from a hostname, never a bare IP.** YouTube refuses embeds on pages opened as `http://<ip>/` (error 150, every track fails). Locally, open **http://localhost:8000**. On the VM, use the Azure DNS name (see HTTPS below).
- The embed must stay **visible and at least 200×200 px** (YouTube API terms). The player shows the video where the gradient art used to be, and onboarding previews appear in a small corner card. The app hides YouTube's own controls, so play, pause, seek and volume go through Attune and are logged exactly as before.
- Videos that fail to play (removed, or blocked in a region) log `audio_error` and the app moves to the next song.
- YouTube may show **ads**. They show up as `stall` events and do not count as listening time. Mention this in Methods.
- Privacy-enhanced mode (`youtube-nocookie.com`) is used, and the consent text says songs are streamed through YouTube (`consent_version` bumped to `v2-2026-12`).
- Familiar songs probably raise likes and completion rates overall. All three conditions draw from the same pool, so the A/B/C comparison stays fair. The `tracks.origin` column (`opm` / `western`) allows a breakdown in the analysis.

## Deploy on the Azure VM (checklist 4.9)

Prerequisite: FMA guide Steps 1–8 are done (`/srv/audio/<sub>/<id>.mp3` and `~/data/pool_final.csv` exist).

```bash
ssh azureuser@<VM_PUBLIC_IP>
sudo apt install -y python3-venv sqlite3
git clone https://github.com/draezzz/empathy_music_recommender.git ~/empathy_music_recommender
cd ~/empathy_music_recommender/app/backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p ~/empathy_data

sudo cp ../deploy/empathy.env.example /etc/empathy.env && sudo chmod 600 /etc/empathy.env
sudo nano /etc/empathy.env                       # set ADMIN_TOKEN (and paths if different)

sudo cp ../deploy/empathy.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now empathy
sudo systemctl status empathy                    # logs: journalctl -u empathy -f

# Stop the Step 8 smoke-test uvicorn if it is still running: pkill -f smoke_test
sudo cp ../deploy/nginx_empathy.conf /etc/nginx/sites-available/empathy
sudo nginx -t && sudo systemctl reload nginx
curl http://localhost/health                     # tracks ≈ 2000, study1_model_loaded: true
```

**HTTPS (required for the YouTube pool; otherwise recommended, since some phone browsers limit audio and storage on plain HTTP):**

1. In Azure Portal → VM → Public IP → Configuration, set a DNS name label, e.g. `empathy-g8`. That gives `empathy-g8.<region>.cloudapp.azure.com`.
2. Open inbound port **443** in the Network Security Group.
3. Set `server_name` in `/etc/nginx/sites-available/empathy` to that DNS name, then run:
   `sudo apt install -y certbot python3-certbot-nginx && sudo certbot --nginx -d <dns-name>`

**Updating after a `git pull`:** `sudo systemctl restart empathy`. Freeze the code (tag a release, checklist 6.6) before the main study.

**Daily backup and monitoring (checklist 7.7):**

```bash
# crontab -e   → daily 03:00 backup, keep 14 days
0 3 * * * sqlite3 /home/azureuser/empathy_data/empathy.db ".backup /home/azureuser/empathy_data/backup-$(date +\%F).db" && find /home/azureuser/empathy_data -name 'backup-*.db' -mtime +14 -delete

curl -H "X-Admin-Token: $TOKEN" https://<host>/api/admin/summary                 # counts per table/condition
curl -H "X-Admin-Token: $TOKEN" -o plays.csv https://<host>/api/admin/export/plays.csv
# tables: users sessions plays events decisions self_reports ratings tracks
```

Copy backups off the VM (`scp`) before deleting the resource group. **Never commit the database or exports to the repo.**

## Data recorded

| Table | One row per | Key fields |
| --- | --- | --- |
| `users` | participant | random ID `P-XXXXXX` (no PII), consent version and time, Latin-square row and order, skip baseline (EMA, updated after every session with ≥ 3 plays) |
| `sessions` | listening session | condition, wall-clock start, local hour, timezone offset, pre-session need state, activity, end reason, session skip rate |
| `plays` | track played | queue position, listened sec, **played %**, **skip_50** (Next pressed and < 50 % played), **skip_30** (< 30 %), seeks, pauses, replays, volume start/end/min, # volume changes, seconds the tab was hidden |
| `events` | raw client event | `user_id, session_id, condition, track_id, queue_position, event_type, client_ts_ms (wall clock), tz_offset_min, position_sec, duration_sec, volume, muted, payload` |
| `decisions` | track boundary | live feature JSON, Study 1 model next-skip probability, triggered, confidence, inferred and target state, λ, reason, ranked queue with taste/fit scores |
| `self_reports` | answer | `pre` (need state, activity, valence/arousal), `probe` (fit 1–5 or skipped), `post` (need state, valence/arousal, Likert answers JSON, open text) |
| `ratings` | onboarding rating | like (+1) / dislike (−1), preview seconds listened |

Event types: `consent_given, onboarding_preview, onboarding_done, session_created, pre_submit, track_start, play, pause, seek, volumechange, replay, next, track_end, stall, audio_error, autoplay_blocked, visibility_hidden, visibility_visible, mood_chip, probe_shown, probe_answer, probe_skip, session_end, post_submit`.

Notes for Methods:

- **Skip definition:** only *Next pressed* counts as a skip. The < 50 % / < 30 % thresholds are identical to Study 1. A track that ends naturally, or is cut off by the session ending, is never a skip.
- **Played %** is the time actually spent playing ÷ track duration (seeking forward does not add listening time), capped at 100 %.
- **Volume** is the in-browser player volume only. Device and OS volume cannot be observed. Tracks are loudness-normalized (FMA guide Step 7), so volume moves are not just reactions to loud masters.
- **Volume** is the in-browser player volume only. Device and OS volume cannot be observed. FMA tracks are loudness-normalized (FMA guide Step 7), and YouTube applies its own loudness normalization, so volume moves are not just reactions to loud masters.
- `visibility_hidden` / `hidden_sec` support the "unattended playback" failure analysis (8.3).
- `prev_gap_sec` is measured start-to-start between consecutive tracks.
- Tracks are never repeated for a participant across sessions, and onboarding tracks are never played in sessions. This keeps conditions comparable.

## What Phase 5 tunes (no code change needed: `study_config.json`)

- `need_states.*.target` are the Echonest ranges per need state (checklist 5.5).
- `ranking.lambda_state` is λ in `score = λ·fit + (1−λ)·taste` (5.6). `mmr_lambda` sets variety. `skip_penalty` and `skip_penalty_decay` set the soft decaying skip penalty (B). `state_decay` sets how long a B trigger keeps steering.
- `inference.*` holds the B direction rules (volume deltas, skipped-energy cut-offs). Trigger thresholds come from `mismatch_detection/outputs/study2_seed_config.json`.
- `baseline.*` holds the per-participant skip baseline (5.9): EMA after every session with ≥ 3 plays, kept overall and per time of day (morning / afternoon / evening / night). The baseline used for the z-score is the time-of-day value shrunk toward the overall one (`shrinkage_k`), so one odd night session barely moves it.
- `session_minutes_*`, `fit_probe_every_n_tracks`, `onboarding_n_tracks`, `mood_chip_conditions`, and the question wording. Bump `consent_version` whenever the consent text changes.

The B direction rules are a first, explainable heuristic. They are not a trained need-state model yet (checklist 5.4 / 6.4). Every decision is logged with its inputs, so a model can be fit on pilot data and compared offline with [analysis/train_need_state.py](../analysis/train_need_state.py).

### Before the pilot: check the target ranges against the real pool (5.5)

On the VM, as `azureuser`:

```bash
cd ~/empathy_music_recommender/app/backend
.venv/bin/python scripts/check_pool_coverage.py ~/data/pool_final.csv
```

For each need state it reports how many of the ~2,000 tracks fit well, which descriptor range is the bottleneck, and how much the states overlap. If a state is flagged `LOW`, widen the named range in `study_config.json`, re-run, then `sudo systemctl restart empathy`.

### After the pilot

See [analysis/README.md](../analysis/README.md): export → `prepare_study2.py` → `train_need_state.py`. These check whether the Study 1 trigger holds on live data (6.3) and whether a trained need-state model beats the rules (6.4).

## Licenses / credits used by the app

FastAPI, Starlette, SQLAlchemy, Pydantic, NumPy, uvicorn (MIT/BSD); LightGBM (MIT), scikit-learn (BSD), pandas (BSD), joblib (BSD) for loading the Study 1 model. Familiar-songs pool: songs are streamed through the YouTube IFrame Player API under YouTube's terms (title and artist are shown in the player), with audio descriptors from public Spotify audio-feature datasets. Dev/FMA pool: FMA audio under each track's Creative Commons license (artist, title and license are shown in the player).
FastAPI, Starlette, SQLAlchemy, Pydantic, NumPy, uvicorn (MIT/BSD); LightGBM (MIT), scikit-learn (BSD), pandas (BSD), joblib (BSD) for loading the Study 1 model; FMA audio under each track's Creative Commons license (artist, title and license are shown in the player).