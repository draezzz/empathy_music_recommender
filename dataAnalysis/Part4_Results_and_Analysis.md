# 4. Results and Analysis

## 4.1 Study 1: Offline signal validation (RQ3, part 1)

We trained models to predict whether the next track would be skipped, using 11.9 million track transitions from 2,500 Yambda-50M users. LightGBM performed best (ROC-AUC 0.885), though all three models were close (Table 1).

**Table 1. Next-skip prediction, 5-fold user-grouped cross-validation**

| Model / feature set | Features | ROC-AUC | Macro-F1 | Brier |
| --- | --- | --- | --- | --- |
| Logistic regression | 15 | 0.876 | 0.788 | 0.143 |
| Random forest | 15 | 0.883 | 0.788 | 0.140 |
| **LightGBM, full (skip + context + user baseline)** | 15 | **0.885** | **0.789** | **0.138** |
| LightGBM, context only | 4 | 0.857 | 0.767 | 0.153 |
| LightGBM, skip only | 7 | 0.868 | 0.780 | 0.145 |
| LightGBM, skip + context | 11 | 0.881 | 0.785 | 0.140 |

- **Feature sets:** skip features alone beat context alone, and combining them gave the largest gain (Figure 1b).
- **Traffic type:** AUC was 0.911 on recommended tracks and 0.856 on tracks users chose themselves.
- **Strongest features:** by mean SHAP value, these were the share of the current song played (0.82) and the mean share played over the last four songs (0.77). Next came the user's usual skip rate (0.33) and time into the session (0.29) (Figure 1a).
- **Skip bursts:** the burst flag itself had a small SHAP value (0.03). Even so, the next track was skipped 61–72% of the time after a burst, against 13–38% without one (Figure 1c).

![Figure 1](figures/fig1_study1_signals.png)

*Figure 1. Study 1: (a) which signals predict the next skip, (b) ROC-AUC by feature set and model, (c) next-skip rate by skip burst and skip rate relative to the user's own baseline.*

## 4.2 Study 2: User study

Eight participants each used all three conditions, giving 24 sessions averaging 13.9 minutes (SD 2.8). Condition orders were BCA (4 participants), ABC (3) and CAB (1). Before their sessions, participants most often wanted to energize (13 sessions), then wind down (6) and focus (5).

Every participant rated every condition, so we used simple tests for paired data:

- **Friedman test:** do the three conditions differ at all?
- **Wilcoxon signed-rank test:** B vs. A (H1), B vs. C (H2), and mood before vs. after each session.
- **Spearman correlation:** logged behaviour vs. ratings across all 24 sessions (RQ3).

Results are significant at p < .05.

### Ratings by condition (RQ1, RQ2)

No post-session rating differed significantly between conditions (Table 2, Figure 2).

**Table 2. Post-session ratings, mean (SD), n = 8**

| Measure | A: Taste only | B: Inferred need | C: Chosen mood | Friedman p |
| --- | --- | --- | --- | --- |
| Fit | 3.75 (1.39) | 3.75 (0.89) | 4.00 (0.76) | .568 |
| Perceived empathy | 3.69 (1.39) | 3.62 (0.58) | 3.94 (0.56) | .717 |
| Satisfaction | 3.75 (1.16) | 3.50 (0.93) | 3.88 (0.83) | .289 |
| Effort (lower = better) | 3.25 (1.28) | 2.88 (0.35) | 2.62 (1.19) | .582 |
| Stayed focused on activity | 3.88 (1.36) | 3.50 (0.93) | 4.00 (0.76) | .280 |
| Would keep listening | 4.00 (1.20) | 3.75 (0.71) | 3.88 (0.83) | .882 |
| Overall (7-item mean) | 3.64 (1.14) | 3.55 (0.57) | 3.86 (0.67) | .648 |

![Figure 2](figures/fig2_ratings_by_condition.png)

*Figure 2. Post-session ratings by condition. Grey lines link each participant's three sessions; black diamonds show the mean ± SD.*

**Table 3. Wilcoxon signed-rank tests for condition B (participants who rated B better / the same / worse)**

| Measure | B vs. A (H1) | p | B vs. C (H2) | p |
| --- | --- | --- | --- | --- |
| Fit | 3 / 2 / 3 | 1.000 | 1 / 3 / 4 | .750 |
| Perceived empathy | 4 / 0 / 4 | .828 | 1 / 3 / 4 | .375 |
| Satisfaction | 2 / 3 / 3 | .812 | 1 / 2 / 5 | .531 |
| Effort (better = less effort) | 4 / 2 / 2 | .531 | 2 / 3 / 3 | .750 |
| Stayed focused on activity | 1 / 3 / 4 | .562 | 0 / 5 / 3 | .250 |
| Would keep listening | 3 / 1 / 4 | .766 | 2 / 3 / 3 | 1.000 |
| Overall (7-item mean) | 4 / 0 / 4 | 1.000 | 2 / 1 / 5 | .375 |

**RQ1 / H1.** B and A had the same mean fit (3.75). Three participants preferred B, three preferred A, and two rated them equally (p = 1.00). No other measure differed significantly either, so H1 is not supported.

**RQ2 / H2.** B scored slightly worse than C on every measure, but no difference was significant. B also did not require less effort than C (p = .75), so H2 is not supported.

### What condition B actually did

B changed the music in only 3 of 8 sessions (Table 4). Its direction matched what the participant wanted once, partly matched once, and went the wrong way once. In that case the night-time rule switched to "wind down" for someone who wanted to energize. In four of the five sessions where B never adapted, the participant skipped nothing, so B had no signal to act on and behaved much like A. Most of the B condition therefore did not test adaptation.

**Table 4. What condition B did in each session**

| Wanted | Time | Songs skipped | B adapted | Toward | Fit A / B / C |
| --- | --- | --- | --- | --- | --- |
| Focus | afternoon | 25 of 28 | 25× | Focus | 2 / 3 / 4 |
| Focus | morning | 5 of 10 | 4× | Energize ×2, focus ×2 | 5 / 3 / 3 |
| Energize | night | 5 of 8 | 3× | Wind down | 3 / 3 / 4 |
| Wind down | night | 3 of 7 | no | – | 5 / 5 / 5 |
| Focus | night | 0 of 5 | no | – | 5 / 4 / 5 |
| Energize | morning | 0 of 4 | no | – | 5 / 3 / 4 |
| Wind down | night | 0 of 5 | no | – | 2 / 4 / 4 |
| Energize | afternoon | 0 of 3 | no | – | 3 / 5 / 3 |

### Listening behaviour and mood

Participants listened longer in B than in A (14.5 vs. 12.9 minutes; 7 of 8 participants; Wilcoxon p = .047). This was the only significant difference between conditions. Otherwise the three conditions behaved alike:

- **Skip rate:** 30%, 30% and 29% for A, B and C (Friedman p = .48).
- **Share of each song played:** 69%, 64% and 67% (p = .88).
- **Control actions per song:** 0.44, 0.49 and 0.48 (p = .96).

Mood valence rose significantly from before to after only in C (+0.30, p = .039). A (+0.13, p = .95) and B (+0.09, p = .38) showed no significant change. Arousal did not change significantly in any condition.

### Which signals relate to the ratings (RQ3, part 2)

Study 1 showed that skip signals predict skipping offline; here we check whether they also reflect how participants rated their sessions. Skip behaviour tracked how participants rated a session, while time of day and volume changes did not (Figure 3). Across the 24 sessions (Spearman):

- **Share of each song played:** higher in sessions rated higher for satisfaction (ρ = .61, p = .001), overall (ρ = .55, p = .005), empathy (ρ = .53, p = .008) and fit (ρ = .41, p = .049).
- **Skip rate:** sessions with more skips were rated lower for empathy (ρ = −.53), satisfaction (ρ = −.52), would keep listening (ρ = −.52) and overall (ρ = −.48), all p < .05.
- **No relation:** night vs. day sessions and net volume change were not related to any rating.

H3 is partly supported: skip behaviour was informative in both studies, while time of day could not be tested in Study 1 and showed no relation to ratings in Study 2.

![Figure 3](figures/fig3_behaviour_vs_ratings.png)

*Figure 3. Spearman correlations between logged behaviour and post-session ratings across 24 sessions; an asterisk marks p < .05.*

### Participant comments

One participant was unsure whether some instrumentals were AI-generated. The same participant liked the taste-only selection best and felt the inferred-need songs suited their mood, even though they don't like K-pop, J-pop or C-pop.

### Summary

In summary, inferred-need recommendations did not outperform taste-only (H1) or chosen-mood (H2) recommendations, largely because condition B rarely had skip signals to act on. Skip behaviour, however, consistently reflected how well the music fit (H3).
