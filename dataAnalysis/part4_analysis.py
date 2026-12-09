"""Part 4 (Results and Analysis) of the ATTUNE paper: statistics, tables and figures.

Reads
  - the final Study 2 responses (one row per participant x session):
      dataAnalysis/EMPATHY Project Responses.xlsx
  - the Study 1 outputs already in the repo: mismatch_detection/outputs/study1_*.csv

Writes
  - dataAnalysis/tables/*.csv          every number quoted in Part 4
  - dataAnalysis/figures/*.png         300 dpi figures (pandas + seaborn)
  - dataAnalysis/results_summary.txt   the key numbers in one readable file

Run from the repository root:
    python dataAnalysis/part4_analysis.py

The tests are kept simple. Every participant used all three conditions and the ratings are on a
1-5 scale, so we use the standard non-parametric tests for paired data:
  1. Mean and standard deviation per condition.
  2. Friedman test: do the three conditions differ at all?
  3. Wilcoxon signed-rank test for two planned pairs: B vs A (H1) and B vs C (H2).
  4. Wilcoxon signed-rank test of mood before vs after, within each condition.
  5. Spearman correlation between logged behaviour and ratings, over all 24 sessions (RQ3).
p < .05 counts as significant. No corrections or effect sizes, to keep it simple.

Note: the raw "fit_checks_answered(1-5)" column was partly turned into dates by Excel ("3 3" became
2026-03-03), so the in-session fit check uses the "fit checks average" column instead.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_XLSX = HERE / "EMPATHY Project Responses.xlsx"
STUDY1 = ROOT / "mismatch_detection" / "outputs"
FIG_DIR, TAB_DIR = HERE / "figures", HERE / "tables"

# ------------------------------------------------------------------ look and feel
CONDS = ["A", "B", "C"]
COND_LABEL = {"A": "A: Taste only", "B": "B: Inferred need", "C": "C: Chosen mood"}
COND_COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}  # colour-blind safe as a set
INK, INK2, AXIS, LINE, SAME = "#191919", "#666666", "#c2c2c2", "#b5b5b5", "#d9d9d9"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1b64be", "#84b9f3", "#efefef", "#f48c8c", "#c92f30"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])


def set_style() -> None:
    sns.set_theme(context="paper", style="ticks", font="Segoe UI", rc={
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"  figure  figures/{name}")


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "n/a"
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


# ------------------------------------------------------------------ data
COLUMNS = {  # name used here -> (spreadsheet column, label for tables and figures)
    "fit": ("SCORE fit", "Fit"),
    "empathy": ("SCORE empathy (avg of 2 items)", "Perceived empathy"),
    "satisfaction": ("SCORE satisfaction", "Satisfaction"),
    "effort": ("SCORE effort (higher = more effort)", "Effort (lower = better)"),
    "focused": ("SCORE unobtrusiveness", "Stayed focused on activity"),
    "keep_listening": ("SCORE willingness to continue", "Would keep listening"),
    "overall": ("SCORE overall (effort flipped)", "Overall (7-item mean)"),
    "skip_rate": ("skip rate", "Skip rate"),
    "pct_played": ("avg % of each song played", "Mean % of song played"),
    "controls": ("control actions per song", "Control actions per song"),
    "minutes": ("minutes_listened", "Minutes listened"),
    "volume_change": ("volume net change", "Net volume change"),
    "fit_check": ("fit checks average", "In-session fit check"),
    "b_adaptations": ("B: times app changed the music", "B: adaptations"),
}
LABEL = {k: v[1] for k, v in COLUMNS.items()}
RATINGS = ["fit", "empathy", "satisfaction", "effort", "focused", "keep_listening", "overall"]
BEHAVIOUR = ["skip_rate", "pct_played", "controls", "minutes"]
ITEMS = [  # raw questionnaire items, used to check the SCORE columns
    "after: The songs fit what I needed during this session.",
    "after: The app seemed to understand how I was feeling.",
    "after: The music adjusted to my state in a way that felt considerate.",
    "after: Overall, I am satisfied with the music I got.",
    "after: I had to put in a lot of effort to get suitable music.",
    "after: I was able to stay focused on my activity without thinking about the music player.",
    "after: I would keep listening with this app in a similar moment.",
]


def load(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path)
    raw = raw[raw["counts_in_analysis"].astype(str).str.lower().eq("yes")].copy()
    d = pd.DataFrame({
        "participant_id": raw["participant_id"],
        "cond": raw["condition"].str[0],
        "order": raw["condition_order"],
        "time_of_day": raw["time of day"],
        "need_before": raw["before_music_wanted"],
        "valence_before": raw["before_valence(-1..1)"], "valence_after": raw["after_valence(-1..1)"],
        "arousal_before": raw["before_arousal(-1..1)"], "arousal_after": raw["after_arousal(-1..1)"],
        "songs_played": raw["songs_played"], "songs_skipped": raw["songs_skipped"],
        "b_changed_toward": raw["B: changed toward"],
        "comments": raw["comments"],
    })
    for k, (col, _) in COLUMNS.items():
        d[k] = pd.to_numeric(raw[col], errors="coerce")
    d["night"] = d["time_of_day"].eq("night").astype(int)

    # The SCORE columns were made in the spreadsheet: recompute them from the raw items and stop if they disagree.
    it = raw[ITEMS].astype(float).to_numpy()
    check = {"fit": it[:, 0], "empathy": it[:, 1:3].mean(1), "satisfaction": it[:, 3], "effort": it[:, 4],
             "focused": it[:, 5], "keep_listening": it[:, 6],
             "overall": np.c_[it[:, :4], 6 - it[:, 4], it[:, 5:]].mean(1)}
    for k, v in check.items():
        assert np.allclose(d[k], v, atol=0.006), f"SCORE column for {k} does not match the raw items"
    return d.reset_index(drop=True)


def by_participant(d: pd.DataFrame, m: str) -> pd.DataFrame:
    """One row per participant, one column per condition."""
    return d.pivot(index="participant_id", columns="cond", values=m)[CONDS]


# ------------------------------------------------------------------ the tests
def table_means(d: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Mean and SD per condition."""
    g = d.groupby("cond")[measures]
    out = pd.DataFrame({"measure": measures, "label": [LABEL[m] for m in measures]})
    for c in CONDS:
        out[f"{c}_mean"] = g.mean().loc[c].to_numpy()
        out[f"{c}_sd"] = g.std().loc[c].to_numpy()
    return out


def table_friedman(d: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Friedman test: do A, B and C differ? Uses only participants with all three values."""
    rows = []
    for m in measures:
        w = by_participant(d, m).dropna()
        res = stats.friedmanchisquare(w.A, w.B, w.C)
        rows.append({"measure": m, "label": LABEL[m], "n": len(w), "chi2": res.statistic, "p": res.pvalue})
    return pd.DataFrame(rows)


def table_wilcoxon(d: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Wilcoxon signed-rank test for B vs A (H1) and B vs C (H2)."""
    rows = []
    for m in measures:
        w = by_participant(d, m).dropna()
        for other, hyp in (("A", "H1"), ("C", "H2")):
            diff = w.B - w[other]
            res = stats.wilcoxon(w.B, w[other]) if (diff != 0).any() else None
            rows.append({"measure": m, "label": LABEL[m], "comparison": f"B vs {other}", "hypothesis": hyp,
                         "n": len(w), "mean_B": w.B.mean(), "mean_other": w[other].mean(),
                         "mean_difference": diff.mean(), "B_higher": int((diff > 0).sum()),
                         "same": int((diff == 0).sum()), "B_lower": int((diff < 0).sum()),
                         "W": res.statistic if res else np.nan, "p": res.pvalue if res else 1.0})
    return pd.DataFrame(rows)


def table_mood(d: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank test of mood after vs before, within each condition."""
    rows = []
    for c in CONDS:
        s = d[d.cond == c]
        for dim in ("valence", "arousal"):
            res = stats.wilcoxon(s[f"{dim}_after"], s[f"{dim}_before"])
            rows.append({"condition": c, "dimension": dim, "mean_before": s[f"{dim}_before"].mean(),
                         "mean_after": s[f"{dim}_after"].mean(),
                         "mean_change": (s[f"{dim}_after"] - s[f"{dim}_before"]).mean(),
                         "W": res.statistic, "p": res.pvalue})
    return pd.DataFrame(rows)


SIGNALS = {"skip_rate": "Skip rate", "pct_played": "Mean % played", "controls": "Control actions / song",
           "volume_change": "Net volume change", "night": "Night session"}
OUTCOMES = {"fit": "Fit", "empathy": "Empathy", "satisfaction": "Satisfaction", "effort": "Effort",
            "keep_listening": "Would keep listening", "overall": "Overall"}


def table_spearman(d: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between each logged signal and each rating, over all sessions."""
    rows = []
    for s, sl in SIGNALS.items():
        for o, ol in OUTCOMES.items():
            res = stats.spearmanr(d[s], d[o])
            rows.append({"signal": sl, "rating": ol, "n_sessions": len(d), "rho": res.statistic, "p": res.pvalue})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def participant_offsets(d: pd.DataFrame) -> dict:
    ids = sorted(d.participant_id.unique())
    return dict(zip(ids, np.linspace(-0.16, 0.16, len(ids))))


def within_panel(ax: plt.Axes, d: pd.DataFrame, m: str, ylim: tuple[float, float], offs: dict) -> None:
    """Each participant's line across A/B/C (grey), their scores (condition colour), and the mean +- SD (black)."""
    long = d[["participant_id", "cond", m]].dropna().copy()
    long["x"] = long.cond.map({c: i for i, c in enumerate(CONDS)}) + long.participant_id.map(offs)
    sns.lineplot(data=long, x="x", y=m, units="participant_id", estimator=None, color=LINE, linewidth=0.9, ax=ax)
    sns.scatterplot(data=long, x="x", y=m, hue="cond", palette=COND_COLOR, hue_order=CONDS, s=34,
                    edgecolor="white", linewidth=0.8, legend=False, ax=ax, zorder=2)
    long["xm"] = long.cond.map({c: i + 0.36 for i, c in enumerate(CONDS)})
    sns.pointplot(data=long, x="xm", y=m, native_scale=True, errorbar="sd", color=INK, markers="D",
                  markersize=4.5, linestyle="none", err_kws={"linewidth": 1.4}, capsize=0.08, ax=ax)
    ax.set_xticks(range(3), [COND_LABEL[c].replace(": ", ":\n") for c in CONDS])
    ax.set(xlim=(-0.45, 2.65), ylim=ylim, xlabel="", ylabel="")
    ax.yaxis.grid(True)


def legend_handles() -> list:
    return [Line2D([], [], color=LINE, lw=1.2, label="One participant"),
            Line2D([], [], color=INK, marker="D", ms=5, lw=1.4, label="Mean ± SD")]


def fig_study1(name: str) -> None:
    shap = pd.read_csv(STUDY1 / "study1_shap_importance.csv")
    ablation = pd.read_csv(STUDY1 / "study1_ablation.csv")
    models = pd.read_csv(STUDY1 / "study1_model_comparison.csv")
    thr = pd.read_csv(STUDY1 / "study1_trigger_thresholds.csv")

    group = {**dict.fromkeys(["curr_skip_50", "curr_skip_30", "curr_played_pct", "skip_rate_last4",
                              "early_skip_ratio_last4", "skip_burst", "mean_played_pct_last4"], "Skip behaviour"),
             **dict.fromkeys(["session_position", "session_elapsed_sec", "prev_gap_sec", "is_organic"], "Session context"),
             **dict.fromkeys(["user_baseline_skip", "skip_rate_zscore", "prior_like", "prior_dislike"], "User baseline")}
    names = {"curr_played_pct": "% of current song played", "mean_played_pct_last4": "Mean % played, last 4",
             "user_baseline_skip": "User's usual skip rate", "session_elapsed_sec": "Time into session",
             "session_position": "Track number in session", "prev_gap_sec": "Gap since previous track",
             "is_organic": "User-chosen (not recommended)", "skip_rate_zscore": "Skip rate vs. own baseline (z)",
             "early_skip_ratio_last4": "Early-skip share, last 4", "skip_burst": "Skip burst (2+ of last 4)",
             "prior_like": "Previously liked", "skip_rate_last4": "Skip rate, last 4"}
    shap = shap[shap.Mean_Abs_SHAP > 1e-3].assign(group=lambda t: t.Feature.map(group), name=lambda t: t.Feature.map(names))
    group_color = {"Skip behaviour": "#6a4ce2", "Session context": "#008a17", "User baseline": "#ee7fac"}

    fig = plt.figure(figsize=(13, 4.4), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1.15])
    ax = fig.add_subplot(gs[0])
    sns.barplot(data=shap, y="name", x="Mean_Abs_SHAP", hue="group", palette=group_color, dodge=False,
                width=0.72, edgecolor="white", linewidth=1, ax=ax)
    for i, v in enumerate(shap.Mean_Abs_SHAP):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set(xlabel="Mean |SHAP value| (impact on predicted next skip)", ylabel="", xlim=(0, 0.95),
           title="(a) Which signals predict the next skip")
    ax.legend(title="", frameon=False, loc="lower right")
    ax.xaxis.grid(True)

    ax = fig.add_subplot(gs[1])
    ab = ablation.assign(name=["Context only (4)", "Skip only (7)", "Skip + context (11)", "+ user baseline (15)"],
                         kind="LightGBM, feature subsets")
    mod = models[models.Traffic.eq("All")].assign(
        name=lambda t: t.Model.replace({"LogisticRegression": "Logistic regression", "RandomForest": "Random forest"}) + " (15)",
        kind="All features, by model")
    both = pd.concat([ab, mod])
    sns.pointplot(data=both, y="name", x="ROC_AUC", hue="kind", palette={"LightGBM, feature subsets": "#6a4ce2",
                  "All features, by model": INK2}, linestyle="none", markersize=6, ax=ax)
    for i, v in enumerate(both.ROC_AUC):
        ax.text(v + 0.0012, i, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
    ax.axhline(3.5, color=AXIS, lw=0.8)
    ax.set(xlabel="ROC-AUC, 5-fold user-grouped CV", ylabel="", xlim=(0.85, 0.892),
           title="(b) Skip signals add most over context")
    ax.legend(title="", frameon=False, loc="upper right")
    ax.xaxis.grid(True)

    ax = fig.add_subplot(gs[2])
    order = ["<=0 (Normal/Below)", "0 to 1.0", "1.0 to 1.5", "1.5 to 2.0", ">2.0 (Extreme Spike)"]
    rate = thr.pivot(index="skip_burst", columns="z_bin", values="Actual_Next_Skip_Rate")[order]
    count = thr.pivot(index="skip_burst", columns="z_bin", values="Sample_Count")[order]
    annot = rate.map(lambda v: f"{v:.0%}") + "\n" + count.map(lambda n: f"n={n / 1e6:.2f}M" if n >= 1e6 else f"n={n / 1e3:.0f}k")
    sns.heatmap(rate, annot=annot, fmt="", cmap=SEQUENTIAL, vmin=0, vmax=0.8, linewidths=2, linecolor="white",
                annot_kws={"fontsize": 7.5}, cbar_kws={"label": "Next track skipped", "format": "{x:.0%}", "shrink": 0.8}, ax=ax)
    ax.set_xticklabels(["≤ 0", "0–1", "1–1.5", "1.5–2", "> 2"], rotation=0)
    ax.set_yticklabels(["No burst", "Skip burst"], rotation=0)
    ax.set(xlabel="Skip rate vs. user's own baseline (z-score)", ylabel="",
           title="(c) A skip burst multiplies the next-skip rate")
    fig.suptitle("Figure 1. Study 1: offline signal validation on Yambda-50M (2,500 users, 11.9M transitions)",
                 x=0.0, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, name)


def fig_ratings(d: pd.DataFrame, fried: pd.DataFrame, name: str) -> None:
    measures = ["fit", "empathy", "satisfaction", "effort", "focused", "keep_listening"]
    offs = participant_offsets(d)
    p = fried.set_index("measure").p
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, measures):
        within_panel(ax, d, m, (0.6, 5.4), offs)
        ax.set_title(f"{LABEL[m]}\nFriedman p = {fmt_p(p[m])}", fontsize=9.5, loc="left")
        ax.set_yticks(range(1, 6))
    for ax in axes[:, 0]:
        ax.set_ylabel("Rating (1 = strongly disagree, 5 = strongly agree)")
    fig.legend(handles=legend_handles(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"Figure 2. Post-session ratings by condition (n = {d.participant_id.nunique()}, everyone used all three)",
                 x=0.0, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, name)


def fig_b_vs_others(wil: pd.DataFrame, name: str) -> None:
    """How many participants rated B higher, the same, or lower than A (H1) and C (H2)."""
    measures = ["fit", "empathy", "satisfaction", "effort", "focused", "keep_listening", "overall"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True, layout="constrained")
    for ax, other, hyp in zip(axes, ("A", "C"), ("H1", "H2")):
        t = wil[wil.comparison.eq(f"B vs {other}")].set_index("measure").loc[measures]
        t["label"] = [LABEL[m] for m in measures]
        # For effort a lower score is better, so "B better" means B was rated lower
        eff = t.index == "effort"
        t.loc[eff, ["B_higher", "B_lower"]] = t.loc[eff, ["B_lower", "B_higher"]].to_numpy()
        t.loc[eff, "label"] = "Effort (B better = less effort)"
        bars = pd.DataFrame({"B better": t.B_higher, "Same": t.same, f"{other} better": t.B_lower})
        bars.index = t.label
        bars.plot.barh(stacked=True, ax=ax, width=0.7, edgecolor="white", linewidth=2, legend=False,
                       color=[COND_COLOR["B"], SAME, COND_COLOR[other]])
        for i, (lab, row) in enumerate(bars.iterrows()):
            left = 0
            for col, v in row.items():
                if v:
                    ax.text(left + v / 2, i, int(v), ha="center", va="center", fontsize=8.5,
                            color=INK if col == "Same" else "white", fontweight="bold")
                left += v
            ax.text(8.2, i, f"p = {fmt_p(t.p.iloc[i])}", va="center", fontsize=8, color=INK2)
        ax.invert_yaxis()
        ax.set(xlim=(0, 9.6), xticks=range(0, 9, 2), xlabel="Number of participants (out of 8)", ylabel="")
        ax.set_title(f"B vs {other}  ({hyp}: inferred need vs. {COND_LABEL[other][3:].lower()})", loc="left", fontsize=9.5)
        ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.3))
    fig.suptitle("Extra figure A. Which condition each participant rated better (p from the Wilcoxon signed-rank test)",
                 x=0.0, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, name)


def fig_participants(d: pd.DataFrame, name: str) -> None:
    """One row per participant: fit in A/B/C, and what condition B actually did in their session."""
    b = d[d.cond == "B"].set_index("participant_id")
    info = pd.DataFrame({
        "adapt": b.b_adaptations.fillna(0).astype(int), "skips": b.songs_skipped, "played": b.songs_played,
        "need": b.need_before.str.split(" /").str[0], "tod": b.time_of_day,
        "toward": b.b_changed_toward.fillna("").str.replace(r" / [a-z ]+", "", regex=True)
                  .str.replace(r"^([^,]*) x\d+$", r"\1", regex=True),
    }).join(by_participant(d, "fit")).sort_values(["adapt", "B"])
    info["row"] = [f"{pid}   wanted {r.need.lower()}, {r.tod}\n"
                   + (f"B adapted {r.adapt}× → {r.toward.lower()}  ({r.skips}/{r.played} skipped)" if r.adapt
                      else f"B never adapted  ({r.skips}/{r.played} skipped)") for pid, r in info.iterrows()]
    long = info.reset_index().melt(id_vars=["participant_id", "row"], value_vars=CONDS, var_name="cond", value_name="fit")
    long["y"] = long.row.map({r: i for i, r in enumerate(info.row)}) + long.cond.map({"A": -0.18, "B": 0.0, "C": 0.18})

    fig, ax = plt.subplots(figsize=(9, 6.4), layout="constrained")
    for i, (_, r) in enumerate(info.iterrows()):
        if r.adapt:
            ax.axhspan(i - 0.42, i + 0.42, color="#f4f4f4", zorder=0)
        ax.plot([min(r.A, r.B, r.C), max(r.A, r.B, r.C)], [i, i], color=AXIS, lw=1, zorder=1)
    sns.scatterplot(data=long, x="fit", y="y", hue="cond", palette=COND_COLOR, hue_order=CONDS, s=90,
                    edgecolor="white", linewidth=1, ax=ax, zorder=2)
    ax.set_yticks(range(len(info)), info.row, fontsize=8)
    ax.set(ylim=(len(info) - 0.5, -0.5), xlim=(0.7, 5.3), xticks=range(1, 6), xlabel="Fit rating (1-5)", ylabel="")
    ax.xaxis.grid(True)
    h, _ = ax.get_legend_handles_labels()
    ax.legend(h, [COND_LABEL[c] for c in CONDS], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.suptitle(f"Extra figure B. Fit per participant. Condition B changed the music in only {int((info.adapt > 0).sum())} "
                 f"of {len(info)} sessions (shaded rows)", x=0.0, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, name)


def fig_behaviour(d: pd.DataFrame, fried: pd.DataFrame, name: str) -> None:
    limits = {"skip_rate": (-0.05, 1.0), "pct_played": (0, 105), "controls": (-0.05, 1.45), "minutes": (0, 20)}
    offs = participant_offsets(d)
    p = fried.set_index("measure").p
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), layout="constrained")
    for ax, (m, lim) in zip(axes, limits.items()):
        within_panel(ax, d, m, lim, offs)
        ax.set_title(f"{LABEL[m]}\nFriedman p = {fmt_p(p[m])}", fontsize=9.5, loc="left")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100))
    fig.legend(handles=legend_handles(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Extra figure C. Listening behaviour by condition (logged by the player)", x=0.0, ha="left",
                 fontsize=10.5, fontweight="bold")
    save(fig, name)


def fig_mood(d: pd.DataFrame, mood: pd.DataFrame, name: str) -> None:
    m = mood.set_index(["condition", "dimension"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True, sharey=True, layout="constrained")
    for ax, c in zip(axes, CONDS):
        s = d[d.cond == c]
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        for _, r in s.iterrows():
            ax.annotate("", xy=(r.valence_after, r.arousal_after), xytext=(r.valence_before, r.arousal_before),
                        arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1, mutation_scale=8))
        sns.scatterplot(x=s.valence_before, y=s.arousal_before, color="white", edgecolor=INK2, s=22, linewidth=0.8, ax=ax)
        start = s[["valence_before", "arousal_before"]].mean().to_numpy()
        end = s[["valence_after", "arousal_after"]].mean().to_numpy()
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=COND_COLOR[c], lw=2.6, mutation_scale=16))
        v, a = m.loc[(c, "valence")], m.loc[(c, "arousal")]
        ax.set_title(f"{COND_LABEL[c]}\nvalence {v.mean_change:+.2f} (p = {fmt_p(v.p)}), "
                     f"arousal {a.mean_change:+.2f} (p = {fmt_p(a.p)})", loc="left", fontsize=9.5)
        for txt, xy, ha in (("calm, positive", (0.97, -0.97), "right"), ("excited, positive", (0.97, 0.97), "right"),
                            ("tense, negative", (-0.97, 0.97), "left"), ("tired, negative", (-0.97, -0.97), "left")):
            ax.text(*xy, txt, ha=ha, va="center", fontsize=7, color="#9c9c9c", style="italic")
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), xlabel="Valence (unpleasant → pleasant)",
               ylabel="Arousal (calm → energetic)" if c == "A" else "")
        ax.set_aspect("equal")
    fig.suptitle("Extra figure D. Mood before → after each session (thin: participants, thick: mean; p from Wilcoxon test)",
                 x=0.0, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, name)


def fig_signals(corr: pd.DataFrame, name: str) -> None:
    rho = corr.pivot(index="signal", columns="rating", values="rho").loc[list(SIGNALS.values()), list(OUTCOMES.values())]
    p = corr.pivot(index="signal", columns="rating", values="p").loc[rho.index, rho.columns]
    annot = rho.map(lambda v: f"{v:+.2f}") + p.map(lambda v: "*" if v < 0.05 else "")
    fig, ax = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
    sns.heatmap(rho, annot=annot, fmt="", cmap=DIVERGING, vmin=-1, vmax=1, center=0, linewidths=2, linecolor="white",
                annot_kws={"fontsize": 9}, cbar_kws={"label": "Spearman ρ", "shrink": 0.85}, ax=ax)
    ax.set(xlabel="", ylabel="")
    ax.set_xticklabels([t.get_text().replace(" ", "\n", 1) if len(t.get_text()) > 12 else t.get_text()
                        for t in ax.get_xticklabels()], rotation=0)
    fig.suptitle(f"Figure 3. Logged behaviour vs. ratings: Spearman correlation over {int(corr.n_sessions.iloc[0])} sessions\n"
                 "(* p < .05; red = higher together, blue = one goes up as the other goes down)",
                 x=0.0, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, name)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xlsx", nargs="?", default=str(DEFAULT_XLSX))
    args = ap.parse_args()
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    set_style()

    d = load(Path(args.xlsx))
    print(f"Loaded {len(d)} sessions from {d.participant_id.nunique()} participants.")
    d.to_csv(TAB_DIR / "sessions_tidy.csv", index=False)

    measures = RATINGS + BEHAVIOUR
    means = table_means(d, measures + ["fit_check"])
    fried = table_friedman(d, measures)
    wil = table_wilcoxon(d, measures)
    mood = table_mood(d)
    corr = table_spearman(d)
    skips = d.groupby("cond")[["songs_skipped", "songs_played"]].sum().assign(
        skip_rate=lambda t: t.songs_skipped / t.songs_played)
    b = d[d.cond == "B"].set_index("participant_id")
    b_table = pd.DataFrame({"need_before": b.need_before, "time_of_day": b.time_of_day,
                            "songs_skipped": b.songs_skipped, "songs_played": b.songs_played,
                            "b_adaptations": b.b_adaptations.fillna(0).astype(int), "changed_toward": b.b_changed_toward}
                           ).join(by_participant(d, "fit").add_prefix("fit_"))

    for t, f in ((means, "means_by_condition"), (fried, "friedman"), (wil, "wilcoxon_B_vs_A_and_C"),
                 (mood, "mood_before_after"), (corr, "spearman_behaviour_vs_ratings"), (skips, "skips_by_condition"),
                 (b_table, "condition_B_adaptations")):
        t.round(4).to_csv(TAB_DIR / f"{f}.csv", index=t is skips or t is b_table)

    print("Figures:")
    fig_study1("fig1_study1_signals.png")
    fig_ratings(d, fried, "fig2_ratings_by_condition.png")
    fig_b_vs_others(wil, "extra_A_B_vs_A_and_C.png")
    fig_participants(d, "extra_B_participants_and_condition_B.png")
    fig_behaviour(d, fried, "extra_C_behaviour_by_condition.png")
    fig_mood(d, mood, "extra_D_mood_change.png")
    fig_signals(corr, "fig3_behaviour_vs_ratings.png")

    pd.set_option("display.width", 200)
    first = d.drop_duplicates("participant_id")
    lines = [
        "PART 4 RESULTS SUMMARY (generated by dataAnalysis/part4_analysis.py)", "",
        f"Participants: {d.participant_id.nunique()}, sessions: {len(d)}",
        f"Condition orders: {first.order.value_counts().to_dict()}",
        f"Minutes listened: mean {d.minutes.mean():.1f}, SD {d.minutes.std():.1f}",
        f"Need before session: {d.need_before.value_counts().to_dict()}",
        f"Time of day: {d.time_of_day.value_counts().to_dict()}",
        f"Fit check answered in all three sessions by {by_participant(d, 'fit_check').dropna().shape[0]} participants", "",
        "MEANS (SD)", means.round(2).to_string(index=False), "",
        "FRIEDMAN", fried.round(3).to_string(index=False), "",
        "WILCOXON B vs A (H1) and B vs C (H2)", wil.round(3).to_string(index=False), "",
        "MOOD BEFORE vs AFTER (Wilcoxon)", mood.round(3).to_string(index=False), "",
        "SKIPS (pooled)", skips.round(3).to_string(), "",
        "CONDITION B: WHAT IT DID", b_table.to_string(), "",
        "SPEARMAN (all sessions)", corr.pivot(index="signal", columns="rating", values="rho").round(2).to_string(),
        corr.pivot(index="signal", columns="rating", values="p").round(3).to_string(), "",
        "COMMENTS", *[f"  {r.participant_id} ({r.cond}): {r.comments}" for r in d.dropna(subset=["comments"]).itertuples()],
    ]
    (HERE / "results_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tables/, figures/ and results_summary.txt")


if __name__ == "__main__":
    main()
