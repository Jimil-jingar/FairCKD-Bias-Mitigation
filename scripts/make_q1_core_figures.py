# Run from the repository root:  python scripts/make_q1_core_figures.py
"""Redraws Figures 2-6 of the paper (audit, mitigation, trade-off, FairCKD-Select, SHAP) from the original
5-repeat results, in the same visual style as the new Q1 figures (Okabe-Ito colours, panel letters, 300 dpi).
Output: <Research Paper>/Q1 Paper (upgrade-10)/Figures/Q1_Core0[2-6]_*.png"""
import glob
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parents[3] / "Q1 Paper (upgrade-10)" / "Figures"
RES = ROOT / "results"
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9",
         grey="#7F7F7F", dark="#222222")
OLD, YOUNG = C["blue"], C["orange"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titleweight": "bold", "savefig.dpi": 300})
AGE = joblib.load(RES / "nhanes__age-group__routine-blood-tests" / "results.joblib")
G_OLD, G_YOUNG = "Elderly (>=60)", "Non-elderly (<60)"
SHORT = {"Logistic Regression": "Logistic reg.", "Decision Tree": "Decision tree", "Random Forest": "Random forest",
         "SVM": "SVM", "KNN": "k-NN", "Naive Bayes": "Naive Bayes", "XGBoost": "XGBoost"}
METHOD = {"Baseline": "Baseline", "Unawareness (drop sensitive attribute)": "Unawareness",
          "Reweighing (pre-processing)": "Reweighing", "Group-balanced SMOTE (pre-processing)": "Group SMOTE",
          "Exponentiated Gradient (in-processing)": "Exp. Gradient", "Adversarial Debiasing (in-processing)": "Adv. Debiasing",
          "Threshold Optimizer (post-processing)": "Threshold Opt.",
          "Reject Option Classification (post-processing)": "Reject Option",
          "Reweighing + Threshold Optimizer (hybrid)": "RW + Thr. Opt."}
STAGE = {"Baseline": C["grey"], "Unawareness": C["grey"], "Reweighing": C["blue"], "Group SMOTE": C["blue"],
         "Exp. Gradient": C["green"], "Adv. Debiasing": C["green"], "Threshold Opt.": C["red"], "Reject Option": C["red"],
         "RW + Thr. Opt.": C["purple"]}


def panel(ax, letter, x=-0.12, y=1.03):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("  ", name)


def ms(s):
    m, s_ = str(s).split("±"); return float(m), float(s_)


# ---------------------------------------------------------------- Fig 2: sensitivity by age group, 7 classifiers
def fig2():
    raw = AGE["baseline_raw"]
    g = raw.groupby("Model")[[f"TPR [{G_OLD}]", f"TPR [{G_YOUNG}]"]].agg(["mean", "std"])
    order = g[(f"TPR [{G_YOUNG}]", "mean")].sort_values().index
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for i, m in enumerate(order):
        o, oy = g.loc[m, (f"TPR [{G_OLD}]", "mean")], g.loc[m, (f"TPR [{G_OLD}]", "std")]
        y_, yy = g.loc[m, (f"TPR [{G_YOUNG}]", "mean")], g.loc[m, (f"TPR [{G_YOUNG}]", "std")]
        ax.plot([y_, o], [i, i], color="#BBBBBB", lw=3, zorder=1)
        ax.errorbar(o, i, xerr=oy, fmt="o", color=OLD, ms=7, capsize=2, zorder=3, label="Age ≥60" if i == 0 else None)
        ax.errorbar(y_, i, xerr=yy, fmt="o", color=YOUNG, ms=7, capsize=2, zorder=3, label="Age <60" if i == 0 else None)
        ax.text(1.005, i, f"×{o / y_:.1f}", va="center", fontsize=8, color=C["dark"])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT[m] for m in order])
    ax.set_xlim(0, 1); ax.set_xlabel("Sensitivity (CKD detection rate), mean ± SD over 5 repeats")
    ax.text(1.005, len(order) - 0.35, "ratio", fontsize=8, color=C["grey"])
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", alpha=.25)
    save(fig, "Q1_Core02_sensitivity_by_age")


# ---------------------------------------------------------------- Fig 3: eight mitigation methods
def fig3():
    raw = AGE["mitigation_raw"].copy(); raw["M"] = raw["Method"].map(METHOD)
    g = raw.groupby(["Model", "M"])[["EOdds diff", "Balanced acc."]].agg(["mean", "std"])
    meths = list(METHOD.values())
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(meths))
    for ax, (col, lab), let in zip(axs, [("EOdds diff", "Equalized Odds gap (lower is fairer)"),
                                          ("Balanced acc.", "Balanced accuracy")], "ab"):
        for k, (model, mk, off) in enumerate([("Logistic Regression", "o", -0.17), ("XGBoost", "s", 0.17)]):
            for j, m in enumerate(meths):
                if (model, m) not in g.index:
                    continue
                v, s = g.loc[(model, m), (col, "mean")], g.loc[(model, m), (col, "std")]
                ax.errorbar(v, j + off, xerr=s, fmt=mk, color=STAGE[m], mfc=STAGE[m] if k == 0 else "white", ms=6,
                            capsize=2, label=None)
            base = g.loc[(model, "Baseline"), (col, "mean")]
            ax.axvline(base, color=C["grey"], ls=":" if k else "--", lw=1)
        ax.set_xlabel(lab); ax.grid(axis="x", alpha=.25); panel(ax, let, x=-0.03 if let == "b" else -0.3)
    axs[0].set_yticks(y); axs[0].set_yticklabels(meths); axs[0].invert_yaxis()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=C["dark"], ls="", label="Logistic regression"),
         Line2D([], [], marker="s", color=C["dark"], mfc="white", ls="", label="XGBoost"),
         Line2D([], [], color=C["grey"], ls="--", label="LR baseline"), Line2D([], [], color=C["grey"], ls=":", label="XGB baseline")]
    h += [Line2D([], [], marker="o", color=c, ls="", label=l) for l, c in
          [("pre-processing", C["blue"]), ("in-processing", C["green"]), ("post-processing", C["red"]), ("hybrid", C["purple"])]]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14), fontsize=8)
    save(fig, "Q1_Core03_mitigation")


# ---------------------------------------------------------------- Fig 4: fairness-accuracy trade-off + Pareto front
def fig4():
    p = AGE["pareto"].reset_index()
    p["M"] = p["Method"].map(METHOD)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for _, r in p.iterrows():
        ax.scatter(r["EOdds diff"], r["Balanced acc."], s=48, color=STAGE[r["M"]],
                   marker="o" if r["Model"] == "Logistic Regression" else "s", edgecolor="white", lw=.6, zorder=3)
    f = p[p["Pareto-optimal"]].sort_values("EOdds diff")
    ax.plot(f["EOdds diff"], f["Balanced acc."], ls="--", color=C["dark"], lw=1, zorder=2, label="Pareto front")
    s = AGE["select"]
    for strat, mk, col, lab in [("FairCKD-Select", "*", C["red"], "FairCKD-Select (nested CV)"),
                                ("Accuracy-driven selection", "D", C["grey"], "Accuracy-driven selection")]:
        (e, es), (b, bs) = ms(s.loc[strat, "EOdds diff"]), ms(s.loc[strat, "Balanced acc."])
        ax.errorbar(e, b, xerr=es, yerr=bs, fmt=mk, ms=13 if mk == "*" else 8, color=col, mec="black", capsize=2,
                    zorder=5, label=lab)
    ax.axhspan(0.734 - 0.03, 0.74, color=C["green"], alpha=.07, zorder=0)
    ax.text(0.56, 0.706, "tolerance δ = 0.03", fontsize=8, color=C["green"], ha="right")
    for _, r in p.iterrows():
        if r["M"] in ("Baseline", "Reweighing", "Exp. Gradient", "RW + Thr. Opt.", "Reject Option") and r["Model"] == "XGBoost":
            ax.annotate(r["M"], (r["EOdds diff"], r["Balanced acc."]), xytext=(4, -9), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Equalized Odds gap (lower is fairer)"); ax.set_ylabel("Balanced accuracy")
    from matplotlib.lines import Line2D
    h, _ = ax.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", color=C["dark"], ls="", label="Logistic regression"),
          Line2D([], [], marker="s", color=C["dark"], ls="", label="XGBoost")]
    ax.legend(handles=h, loc="lower right", fontsize=7.5); ax.grid(alpha=.2)
    save(fig, "Q1_Core04_tradeoff_pareto")


# ---------------------------------------------------------------- Fig 5: FairCKD-Select across 8 experiments
def fig5():
    rows = []
    for f in sorted(glob.glob(str(RES / "*" / "results.joblib"))):
        r = joblib.load(f); c = r["config"]; s = r["select"]
        data = "NHANES" if c["Dataset"].startswith("NHANES") else ("UCI full" if "Full" in c["Feature set"] else "UCI screening")
        lab = f"{data}: {c['Sensitive attribute']}"
        a, sa = ms(s.loc["Accuracy-driven selection", "EOdds diff"]); b, sb = ms(s.loc["FairCKD-Select", "EOdds diff"])
        ba, bb = ms(s.loc["Accuracy-driven selection", "Balanced acc."])[0], ms(s.loc["FairCKD-Select", "Balanced acc."])[0]
        rows.append((lab, a, sa, b, sb, bb - ba))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for i, (lab, a, sa, b, sb, dba) in enumerate(rows):
        ax.plot([b, a], [i, i], color="#BBBBBB", lw=3, zorder=1)
        ax.errorbar(a, i, xerr=sa, fmt="o", color=C["grey"], ms=7, capsize=2, zorder=3, label="Accuracy-driven" if i == 0 else None)
        ax.errorbar(b, i, xerr=sb, fmt="o", color=C["red"], ms=7, capsize=2, zorder=3, label="FairCKD-Select" if i == 0 else None)
        ax.text(0.68, i, f"{dba * 100:+.1f}", va="center", fontsize=8, ha="right")
    ax.text(0.68, len(rows) - 0.4, "ΔBA (pts)", fontsize=8, ha="right", color=C["grey"])
    ax.axvline(0.1, color=C["green"], ls="--", lw=1); ax.text(0.102, -0.85, "0.10", fontsize=7, color=C["green"])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 0.69); ax.set_ylim(-1, len(rows) - 0.2)
    ax.set_xlabel("Equalized Odds gap, nested CV (mean ± SD)"); ax.legend(loc="upper left"); ax.grid(axis="x", alpha=.25)
    save(fig, "Q1_Core05_select_all_experiments")


# ---------------------------------------------------------------- Fig 6: SHAP reliance by age group
def fig6():
    s = AGE["shap_by_group"].sort_values("Overall", ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    y = np.arange(len(s)); h = 0.38
    ax.barh(y + h / 2, s[G_OLD], h, color=OLD, label="Age ≥60")
    ax.barh(y - h / 2, s[G_YOUNG], h, color=YOUNG, label="Age <60")
    for i, (o, yv) in enumerate(zip(s[G_OLD], s[G_YOUNG])):
        r = o / yv
        if r > 1.3 or r < 0.77:
            ax.text(max(o, yv) + 0.01, i, f"×{r:.1f}", va="center", fontsize=8, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(s.index); ax.set_xlabel("Mean |SHAP value| (XGBoost, NHANES 2017–2018)")
    ax.legend(loc="lower right"); ax.grid(axis="x", alpha=.25)
    save(fig, "Q1_Core06_shap_by_age")


if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5, fig6):
        f()
