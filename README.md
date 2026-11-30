# empathy_group8: Empathic Music Recommendation

Do music recommendations based on inferred behavioral/contextual cues (skips, volume, time of day, session length) better match listeners' in-the-moment needs than taste similarity alone, and how do they compare with explicitly selected mood?

| Folder | What it is |
| --- | --- |
| [mismatch_detection/](mismatch_detection/) | **Study 1**: offline signal validation on Yambda-50M (scripts `src/01`–`06`, results in `outputs/`, Condition B seed rules in `outputs/study2_seed_config.json`). See the guide inside. |
| [analysis/](analysis/) | **Study 2** analysis: data prep (5.1), Condition B checks and need-state model (5.4, 6.3, 6.4). See [analysis/README.md](analysis/README.md). |
| [app/](app/) | **Study 2** prototype: FastAPI + SQLite backend, browser player, conditions A/B/C, event logging, questionnaires, Azure deployment. See [app/README.md](app/README.md). |
| [fma_audioTracks_download_setup_guide.md](fma_audioTracks_download_setup_guide.md) | Building the ~2,000-track FMA audio pool on the Azure VM. |

Datasets: Yambda-50M (Ploshkin et al., 2025, https://huggingface.co/datasets/yandex/yambda) and FMA (Defferrard et al., 2017, https://github.com/mdeff/fma). Never commit raw data, audio, or participant logs.
