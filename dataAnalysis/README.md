# dataAnalysis: Part 4 (Results and Analysis)

`part4_analysis.py` produces every number, table and figure in Part 4 of the paper.
The write-up itself is [Part4_Results_and_Analysis.md](Part4_Results_and_Analysis.md).

```powershell
pip install pandas seaborn scipy openpyxl
python dataAnalysis/part4_analysis.py
```

| Input | |
|---|---|
| `EMPATHY Project Responses.xlsx` | final Study 2 responses, one row per participant × session (not committed, see `.gitignore`) |
| `../mismatch_detection/outputs/study1_*.csv` | Study 1 results |

| Output | |
|---|---|
| `figures/fig1_study1_signals.png` | Study 1: SHAP importance, ablation and model AUCs, next-skip rate by burst × z-score |
| `figures/fig2_ratings_by_condition.png` | each participant's ratings across A/B/C with mean ± SD, Friedman p per panel |
| `figures/fig3_behaviour_vs_ratings.png` | Spearman correlations between logged behaviour and ratings (RQ3) |
| `figures/extra_A_B_vs_A_and_C.png` | not in the paper: how many participants rated B better, the same, or worse than A and C |
| `figures/extra_B_participants_and_condition_B.png` | not in the paper: fit per participant, with what condition B did |
| `figures/extra_C_behaviour_by_condition.png` | not in the paper: skip rate, % played, control actions, minutes listened |
| `figures/extra_D_mood_change.png` | not in the paper: valence/arousal before → after, per condition |
| `tables/*.csv` | means, Friedman, Wilcoxon, mood, Spearman, skips, condition B check |
| `results_summary.txt` | all of the above in one readable file |

Tests (kept simple): mean and SD per condition, Friedman test across A/B/C, Wilcoxon signed-rank test for
B vs A and B vs C, Wilcoxon for mood before vs after, Spearman correlation over all sessions. p < .05.
