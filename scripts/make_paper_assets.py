# Run from the repository root:  python scripts/make_paper_assets.py
"""Journal-ready tables (Excel + CSV) and 300-dpi figures for the Q1 paper, built from saved results
(results/ and results/upgrade10/) plus a decision-curve / calibration analysis on NHANES 2021-23.
Output: <Research Paper>/Q1 Paper (upgrade-10)/{Tables,Figures} and website copies in docs/site/."""
import shutil
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
from fairckd import proposed as P
from fairckd.data import load
from fairckd.nhanes2021 import cohort_comparison, load_nhanes_2021

PAPER = ROOT.parents[3] / "Q1 Paper (upgrade-10)"
FIG, TAB, SITE = PAPER / "Figures", PAPER / "Tables", ROOT / "docs" / "site"
OLD, NEW = ROOT / "results", ROOT / "results" / "upgrade10"
RACE = "nhanes__race-ethnicity__routine-blood-tests"
NH = [("Sex", "nhanes__sex__routine-blood-tests"), ("Race/ethnicity", RACE),
      ("Age group", "nhanes__age-group__routine-blood-tests"), ("Age × Sex", "nhanes__age-x-sex__routine-blood-tests"),
      ("Age × Race", "nhanes__age-x-race__routine-blood-tests"),
      ("Income group", "nhanes__income-group__routine-blood-tests")]
FS = "Routine blood tests (17 features, no kidney-function tests)"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, RED, GREY = "#4C72B0", "#C44E52", "#8C8C8C"


def save(fig, name, site=None):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    if site:
        fig.savefig(SITE / f"{site}.jpg", dpi=110, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)


def copy_fig(src, name, site=None):
    shutil.copy(src, FIG / f"{name}.png")
    if site:
        Image.open(src).convert("RGB").save(SITE / f"{site}.jpg", quality=85)


def tables():
    T = {}
    T["T1_cohorts"] = cohort_comparison(load("nhanes"), load_nhanes_2021())
    R = joblib.load(OLD / RACE / "results.joblib")
    T["T3_baseline_performance"] = R["baseline_performance"]
    T["T3b_baseline_fairness"] = R["baseline_fairness"]
    T["T4_mitigation"] = R["mitigation"]
    rows = []
    for at, slug in NH:
        a = pd.read_csv(NEW / slug / "tables" / "ablation.csv").set_index("Variant")
        e = pd.read_csv(NEW / slug / "tables" / "external.csv").set_index("Model")
        m = pd.read_csv(NEW / slug / "tables" / "mcnemar.csv")
        u, f = a.loc["Unfair baseline (XGBoost)"], a.loc["FairCKD (full)"]
        eu, ef = e.iloc[0], e.loc[[i for i in e.index if i.startswith("FairCKD")][0]]
        rows.append({"Sensitive attribute": at,
                     "Unfair bal. acc.": u["Balanced acc."], "Unfair EOdds": u["EOdds diff"],
                     "FairCKD bal. acc.": f["Balanced acc."], "FairCKD EOdds": f["EOdds diff"],
                     "EOdds change (%)": round(100 * (f["EOdds diff"] - u["EOdds diff"]) / u["EOdds diff"], 1),
                     "Groups with McNemar p<0.05": f"{int((m['p (exact)'] < 0.05).sum())}/{len(m)}",
                     "2021-23 unfair bal. acc.": eu["Balanced acc."], "2021-23 unfair EOdds": eu["EOdds diff"],
                     "2021-23 FairCKD bal. acc.": ef["Balanced acc."], "2021-23 FairCKD EOdds": ef["EOdds diff"]})
    T["T5_fairckd_vs_unfair"] = pd.DataFrame(rows).round(3)
    T["T6_ablation_race"] = pd.read_csv(NEW / RACE / "tables" / "ablation.csv").round(4)
    T["T7_external_race"] = pd.read_csv(NEW / RACE / "tables" / "external.csv").round(3)
    T["T7b_external_group_auc_race"] = pd.read_csv(NEW / RACE / "tables" / "external_group_auc.csv").round(3)
    T["T8_timing_race"] = pd.read_csv(NEW / RACE / "tables" / "timing.csv")
    T["S_group_auc_race"] = pd.read_csv(NEW / RACE / "tables" / "group_auc.csv").round(3)
    T["S_mcnemar_race"] = pd.read_csv(NEW / RACE / "tables" / "mcnemar.csv").round(5)
    T["S_confusion_race"] = pd.read_csv(NEW / RACE / "tables" / "confusion.csv")
    T["S_group_errors_race"] = pd.read_csv(NEW / RACE / "tables" / "group_errors.csv").round(3)
    T["S_summary_all"] = pd.read_csv(NEW / "SUMMARY.csv")
    T["S_label_bias"] = R["label_bias"]
    return T


def dca_and_calibration(T):
    """Decision curve + calibration on the external 2021-23 cohort with the deployed race bundles."""
    nh, nh21 = load("nhanes"), load_nhanes_2021()
    X, y, A = nh21.get(FS, "Race/ethnicity")
    y = y.values
    out, rows = {}, []
    for kind, lab in (("unfair", "Unfair XGBoost"), ("fair", "FairCKD")):
        b = P.load_bundle(nh, FS, "Race/ethnicity", kind)
        out[lab] = b["model"].predict_proba(b["preprocessor"].transform(X))[:, 1]
    pt = np.arange(0.05, 0.51, 0.01)
    fig, ax = plt.subplots(figsize=(6, 4))
    prev = y.mean()
    nb_all = prev - (1 - prev) * pt / (1 - pt)
    for (lab, p), c in zip(out.items(), (GREY, RED)):
        nb = [((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t) for t in pt]
        ax.plot(pt, nb, color=c, lw=2, label=lab)
        for t, v in zip(pt, nb):
            if round(t, 2) in (0.1, 0.15, 0.2, 0.3):
                rows.append({"Model": lab, "Threshold probability": round(t, 2), "Net benefit": round(v, 4)})
    ax.plot(pt, nb_all, color=BLUE, ls="--", label="Treat all"); ax.axhline(0, color="k", lw=.8, label="Treat none")
    ax.set_ylim(-0.02, prev + 0.02); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve - NHANES 2021-23 (external)"); ax.legend(frameon=False)
    save(fig, "Fig9_decision_curve", "u10_decision_curve")
    T["T9_decision_curve"] = pd.DataFrame(rows)
    # calibration by group (FairCKD)
    p = out["FairCKD"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    cal = []
    for g in sorted(np.unique(A)):
        m = (A == g).values
        q = pd.qcut(p[m], 5, duplicates="drop")
        d = pd.DataFrame({"p": p[m], "y": y[m], "bin": q}).groupby("bin", observed=True).mean()
        ax.plot(d["p"], d["y"], marker="o", label=g)
        cal.append({"Group": g, "Mean predicted": round(p[m].mean(), 3), "Observed CKD rate": round(y[m].mean(), 3),
                    "Brier score": round(np.mean((p[m] - y[m]) ** 2), 4)})
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed CKD rate")
    ax.set_title("Calibration by group - FairCKD, NHANES 2021-23"); ax.legend(fontsize=8, frameon=False)
    save(fig, "FigS_calibration_external")
    T["T10_calibration_external"] = pd.DataFrame(cal)


def figures(T):
    # Fig 1 framework
    fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off")
    steps = [("1 Data", "UCI · NHANES 2017-18 (train)\nNHANES 2015-16, 2021-23 (external)"), ("2 Label", "KDIGO: eGFR<60 or ACR≥30\n(race-free CKD-EPI 2021)"),
             ("3 Models", "7 classifiers\nstacking · Optuna"), ("4 Detect + measure", "error rates per group\n5 fairness metrics"),
             ("8 Deploy", "FastAPI · database\nStreamlit · PWA"), ("7 Explain", "SHAP · LIME\nablation · error analysis"),
             ("6 Evaluate", "nested CV · bootstrap CI\nMcNemar · decision curve"), ("5 Mitigate", "8 methods · ExpGrad\nFairCKD: RW + group thresholds")]
    W, H, G = 2.4, 1.3, .35
    for i, (h, s_) in enumerate(steps):
        r, c = divmod(i, 4)
        x, y0 = c * (W + G), (1 - r) * (H + .6)
        col = RED if h[2:] in ("Detect + measure", "Mitigate") else BLUE
        ax.add_patch(plt.Rectangle((x, y0), W, H, color=col, alpha=.12, ec=col, lw=1.2))
        ax.text(x + W / 2, y0 + H * .7, h, ha="center", weight="bold", color=col, fontsize=10.5)
        ax.text(x + W / 2, y0 + H * .3, s_, ha="center", va="center", fontsize=8.5)
        if c < 3:
            ax.annotate("", (x + W + G, y0 + H / 2) if r == 0 else (x + W, y0 + H / 2),
                        (x + W, y0 + H / 2) if r == 0 else (x + W + G, y0 + H / 2), arrowprops=dict(arrowstyle="->", lw=1.3))
    xr = 3 * (W + G) + W / 2
    ax.annotate("", (xr, H), (xr, H + .6), arrowprops=dict(arrowstyle="->", lw=1.3))
    ax.text(5.5, -.35, "Red = fairness layer added by FairCKD", ha="center", color=RED, fontsize=9)
    ax.set_xlim(-.1, 4 * W + 3 * G + .1); ax.set_ylim(-.5, 2 * H + .7)
    save(fig, "Fig1_framework", "u10_framework")
    # Fig 3, 4, 8 from the original experiments
    copy_fig(OLD / RACE / "figures" / "04_sensitivity_by_group.png", "Fig3_detection_by_group_baseline")
    copy_fig(OLD / RACE / "figures" / "07_tradeoff.png", "Fig4_tradeoff_mitigation")
    copy_fig(OLD / RACE / "figures" / "10_shap_by_group.png", "Fig8_shap_by_group")
    copy_fig(NEW / RACE / "figures" / "roc_by_group.png", "Fig5_roc_by_group", "u10_roc_by_group")
    copy_fig(NEW / RACE / "figures" / "ablation.png", "Fig6_ablation", "u10_ablation")
    # Fig 7: FairCKD vs unfair, CV and 2021-23
    t = T["T5_fairckd_vs_unfair"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    x = np.arange(len(t)); w = .2
    for ax, cols, title in ((axs[0], ["Unfair EOdds", "FairCKD EOdds", "2021-23 unfair EOdds", "2021-23 FairCKD EOdds"],
                             "Equalised-odds gap (lower = fairer)"),
                            (axs[1], ["Unfair bal. acc.", "FairCKD bal. acc.", "2021-23 unfair bal. acc.",
                                      "2021-23 FairCKD bal. acc."], "Balanced accuracy")):
        for k, (c, col, h) in enumerate(zip(cols, [GREY, RED, GREY, RED], ["", "", "//", "//"])):
            ax.bar(x + (k - 1.5) * w, t[c], w, color=col, alpha=.85 if k < 2 else .45, hatch=h,
                   label=["Unfair (CV 2017-18)", "FairCKD (CV 2017-18)", "Unfair (2021-23)", "FairCKD (2021-23)"][k])
        ax.set_xticks(x); ax.set_xticklabels(t["Sensitive attribute"], rotation=20, fontsize=8); ax.set_title(title)
    axs[1].set_ylim(.5, .8); axs[0].legend(fontsize=7, frameon=False)
    save(fig, "Fig7_fairckd_vs_unfair_cv_and_2021", "u10_fairckd_vs_unfair")


if __name__ == "__main__":
    for d in (FIG, TAB, SITE):
        d.mkdir(parents=True, exist_ok=True)
    T = tables()
    dca_and_calibration(T)
    figures(T)
    with pd.ExcelWriter(TAB / "FairCKD_Q1_tables.xlsx") as xw:
        for k, v in T.items():
            v.to_excel(xw, sheet_name=k[:31], index=False)
            v.to_csv(TAB / f"{k}.csv", index=False, encoding="utf-8-sig")
    print(T["T5_fairckd_vs_unfair"].to_string()); print(T["T9_decision_curve"].to_string())
    print(T["T10_calibration_external"].to_string()); print("->", PAPER)
