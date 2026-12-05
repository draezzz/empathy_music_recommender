# empathy_group8: Empathic Music Recommendation

Do music recommendations based on inferred behavioral/contextual cues (skips, volume, time of day, session length) better match listeners' in-the-moment needs than taste similarity alone, and how do they compare with explicitly selected mood?

| Folder | What it is |
| --- | --- |
| [mismatch_detection/](mismatch_detection/) | **Study 1**: offline signal validation on Yambda-50M (scripts `src/01`–`06`, results in `outputs/`, Condition B seed rules in `outputs/study2_seed_config.json`). See the guide inside. |
| [analysis/](analysis/) | **Study 2** analysis: data prep (5.1), Condition B checks and need-state model (5.4, 6.3, 6.4). See [analysis/README.md](analysis/README.md). |
| [app/](app/) | **Study 2** prototype: FastAPI + SQLite backend, browser player, conditions A/B/C, event logging, questionnaires, Azure deployment. See [app/README.md](app/README.md). |
| [fma_audioTracks_download_setup_guide.md](fma_audioTracks_download_setup_guide.md) | Building the ~2,000-track FMA audio pool on the Azure VM. |
| [app/backend/scripts/build_pop_pool.py](app/backend/scripts/build_pop_pool.py) | Building the **study track pool**: familiar Western + OPM songs (Spotify audio features) streamed via YouTube. See "Familiar-songs pool" in [app/README.md](app/README.md). |
| [fma_audioTracks_download_setup_guide.md](fma_audioTracks_download_setup_guide.md) | The earlier ~2,000-track FMA audio pool (Creative Commons, self-hosted). Still supported, but replaced as the study pool because participants did not recognise the songs. |

Datasets: Yambda-50M (Ploshkin et al., 2025, https://huggingface.co/datasets/yandex/yambda) and FMA (Defferrard et al., 2017, https://github.com/mdeff/fma). Never commit raw data, audio, or participant logs.
Datasets: Yambda-50M (Ploshkin et al., 2025, https://huggingface.co/datasets/yandex/yambda) trains the Study 1 skip/mismatch model only; it has no song titles and never reaches the app. Songs in the app come from public Spotify audio-feature datasets (Kaggle) and are played with the YouTube IFrame player. FMA (Defferrard et al., 2017, https://github.com/mdeff/fma) remains usable as an alternative pool. Never commit raw data, audio, or participant logs.