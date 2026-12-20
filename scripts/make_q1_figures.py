# Run from the repository root:  python scripts/make_q1_figures.py
"""Journal-quality figures for the extended (Q1) paper, built from results/upgrade10 and the saved model bundles.
Output: <Research Paper>/Q1 Paper (upgrade-10)/Figures/Q1_*.png (300 dpi) and Supplementary S*.png."""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
from fairckd import proposed as P
from fairckd.data import load
from fairckd.nhanes2021 import load_nhanes_2021

OUT = ROOT.parents[3] / "Q1 Paper (upgrade-10)" / "Figures"
SHOTS = OUT / "screenshots"
NEW = ROOT / "results" / "upgrade10"
FS = "Routine blood tests (17 features, no kidney-function tests)"
AGE, RACE = "nhanes__age-group__routine-blood-tests", "nhanes__race-ethnicity__routine-blood-tests"
SETTINGS = [("Sex", "nhanes__sex__routine-blood-tests"), ("Race/ethnicity", RACE), ("Age group", AGE),
            ("Age × Sex", "nhanes__age-x-sex__routine-blood-tests"),
            ("Age × Race", "nhanes__age-x-race__routine-blood-tests"),
            ("Income group", "nhanes__income-group__routine-blood-tests")]
# Okabe-Ito colour-blind-safe palette
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9",
         yellow="#F0E442", grey="#7F7F7F", dark="#222222")
UNFAIR, FAIR = C["grey"], C["red"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titleweight": "bold", "savefig.dpi": 300})


def T(slug, name):
    return pd.read_csv(NEW / slug / "tables" / f"{name}.csv")


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", name)


def short(g):
    return {"Elderly (>=60)": "Age ≥60", "Non-elderly (<60)": "Age <60", "Non-Hispanic White": "White",
            "Non-Hispanic Black": "Black", "Non-Hispanic Asian": "Asian", "Other/Multi-racial": "Other/Multi",
            "Hispanic": "Hispanic"}.get(g, g)


# ------------------------------------------------------------------------------------------------ Fig: pipeline
def fig_pipeline(nh):
    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0, 0.42, 1, 0.58]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    boxes = [(0.1, "Training fold\n(X, y, A)", "NHANES 2017-18\nstratified by y × A", C["sky"]),
             (2.1, "Reweighing", r"$w(a,y)=\dfrac{P(a)P(y)}{P(a,y)}$", C["green"]),
             (4.1, "Optuna (TPE)", "inner 3-fold CV\n" + r"max $BA$ (weighted data)", C["orange"]),
             (6.1, "Out-of-fold\nscores $s_i$", "5-fold cross_val_predict\n(no test data)", C["purple"]),
             (8.1, "Group\nthresholds", r"$t_a=\max\{t: TPR_a(t)\geq TPR^{*}\}$", C["red"])]
    for x, h, s, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.25), 1.75, 1.55, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=col, alpha=.16, ec=col, lw=1.4))
        ax.text(x + .875, 2.42, h, ha="center", va="center", fontweight="bold", fontsize=8.6, color=C["dark"])
        ax.text(x + .875, 1.68, s, ha="center", va="center", fontsize=7.3)
    for x in (1.87, 3.87, 5.87, 7.87):
        ax.add_patch(FancyArrowPatch((x, 2.02), (x + .21, 2.02), arrowstyle="-|>", mutation_scale=11, lw=1.2))
    ax.add_patch(FancyBboxPatch((0.1, 0.12), 9.75, 0.78, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="white", ec=C["dark"], lw=1.1, ls="--"))
    ax.text(4.97, 0.51, r"Deployment:  $\hat{y}(x)=\mathbb{1}[\,f_\theta(x)\geq t_{A(x)}\,]$  -  deterministic: the same "
            "patient always receives the same decision", ha="center", va="center", fontsize=8)
    ax.add_patch(FancyArrowPatch((8.97, 1.22), (8.97, 0.93), arrowstyle="-|>", mutation_scale=11, lw=1.2))
    ax.text(0.05, 3.1, "(a)", fontsize=11, fontweight="bold", va="top")
    # (b) score distributions of CKD patients by age group and the learned thresholds
    b = P.load_bundle(nh, FS, "Age group", "fair")
    X, y, A = nh.get(FS, "Age group")
    s = b["model"].predict_proba(b["preprocessor"].transform(X))[:, 1]
    ax2 = fig.add_axes([0.08, 0.06, 0.86, 0.3])
    bins = np.linspace(0, 1, 41)
    for g, col in (("Elderly (>=60)", C["blue"]), ("Non-elderly (<60)", C["orange"])):
        m = (A == g).values & (y == 1).values
        ax2.hist(s[m], bins=bins, density=True, alpha=.45, color=col, label=f"CKD patients, {short(g)}")
        ax2.axvline(b["group_thresholds"][g], color=col, lw=2, ls="-")
    ax2.axvline(b["threshold"], color=C["dark"], lw=1.4, ls=":", label=f"Single threshold {b['threshold']:.2f}")
    ymax = ax2.get_ylim()[1]
    for (g, col), (dx, ha, yy) in zip((("Elderly (>=60)", C["blue"]), ("Non-elderly (<60)", C["orange"])),
                                    ((.012, "left", .9), (-.012, "right", .9))):
        ax2.text(b["group_thresholds"][g] + dx, ymax * yy, ("$t_{\\geq 60}$" if "Elderly (" in g and "Non" not in g else "$t_{<60}$") + f" = {b['group_thresholds'][g]:.2f}",
                 color=col, fontsize=8, fontweight="bold", ha=ha)
    ax2.set_xlabel("FairCKD score $f_\\theta(x)$ (training data)"); ax2.set_ylabel("Density"); ax2.set_xlim(0, 1)
    ax2.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1, .78))
    panel(ax2, "b", x=-0.07)
    save(fig, "Q1_Fig06_fairckd_pipeline")


# ------------------------------------------------------------------------------------------------ Fig: confusion
def fig_confusion():
    cf = T(AGE, "confusion")
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 5.6))
    for r, model in enumerate(["Unfair baseline (XGBoost)", "FairCKD (full)"]):
        for c, g in enumerate(["Elderly (>=60)", "Non-elderly (<60)"]):
            row = cf[(cf.Model == model) & (cf.Group == g)].iloc[0]
            M = np.array([[row.TN, row.FP], [row.FN, row.TP]], float)
            Rn = M / M.sum(axis=1, keepdims=True)
            ax = axs[r, c]
            ax.imshow(Rn, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{int(M[i, j]):,}\n{Rn[i, j]:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if Rn[i, j] > .55 else C["dark"], fontweight="bold" if i == j else None)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["No CKD", "CKD"]); ax.set_yticks([0, 1])
            ax.set_yticklabels(["No CKD", "CKD"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.spines[:].set_visible(False)
            ax.set_title(f"{'Unfair XGBoost' if r == 0 else 'FairCKD'} - {short(g)}\nsensitivity {row.Sensitivity:.1%}",
                         fontsize=9)
            ax.add_patch(plt.Rectangle((-.5, .5), 2, 1, fill=False, ec=FAIR if r else UNFAIR, lw=2))
    fig.suptitle("Row-normalised confusion matrices by age group (NHANES 2017-18, out-of-fold)", fontsize=10,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "Q1_Fig07_confusion_matrices")


# ------------------------------------------------------------------------------------------------ Fig: ROC
def fig_roc():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, (slug, title), L in zip(axs, ((AGE, "Age group"), (RACE, "Race/ethnicity")), "ab"):
        rp, ga = T(slug, "roc_points"), T(slug, "group_auc")
        groups = [g for g in ga.Group.unique() if g != "All"]
        cols = [C["blue"], C["orange"], C["green"], C["purple"], C["sky"]]
        for g, col in zip(groups, cols):
            for model, ls in (("Unfair baseline (XGBoost)", "--"), ("FairCKD (full)", "-")):
                d = rp[(rp.Group == g) & (rp.Model == model)]
                a = ga[(ga.Group == g) & (ga.Model == model)].iloc[0]
                lab = f"{short(g)}: {a.AUC:.3f} [{a['95% CI low']:.3f}-{a['95% CI high']:.3f}]" if ls == "-" else None
                ax.plot(d.FPR, d.TPR, ls=ls, color=col, lw=1.4 if ls == "-" else 1, alpha=1 if ls == "-" else .6,
                        label=lab)
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=.8)
        ax.set_xlabel("1 - specificity"); ax.set_title(title); ax.set_aspect("equal")
        ax.legend(fontsize=6.6, loc="lower right", title="FairCKD AUC [95% CI]", title_fontsize=6.8)
        panel(ax, L, x=-0.16)
    axs[0].set_ylabel("Sensitivity")
    axs[1].plot([], [], "k-", label="FairCKD"); axs[1].plot([], [], "k--", alpha=.6, label="Unfair XGBoost")
    fig.legend(*[sum(z, []) for z in zip(*[a.get_legend_handles_labels() for a in [axs[1]]])], loc="upper center",
               ncol=2, fontsize=7.5) if False else None
    fig.text(0.5, -0.02, "Solid: FairCKD   ·   Dashed: unfair XGBoost   ·   out-of-fold predictions, 95% CI from 1,000 "
             "stratified bootstrap resamples", ha="center", fontsize=7.5, color=C["grey"])
    fig.tight_layout()
    save(fig, "Q1_Fig08_roc_by_group")


# ------------------------------------------------------------------------------------------------ Fig: forest-style ablation
def fig_ablation():
    order = ["FairCKD (full)", "w/o Optuna tuning", "w/o Reweighing", "w/o Group thresholds",
             "w/o All mitigation (tuned XGBoost)", "Unfair baseline (XGBoost)", "Stacking + RW + group thresholds",
             "Stacking ensemble (no mitigation)", "XGBoost + Exp. Gradient", "XGBoost + Threshold Opt. (randomised)"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    y = np.arange(len(order))[::-1]
    for slug, mk, col, lab in ((AGE, "o", C["blue"], "Age group"), (RACE, "s", C["orange"], "Race/ethnicity")):
        a = T(slug, "ablation").set_index("Variant").reindex(order)
        full = a.loc["FairCKD (full)"]
        for ax, m in zip(axs, ("Balanced acc.", "EOdds diff")):
            v = a[m].values
            ax.hlines(y + (.12 if mk == "o" else -.12), full[m], v, color=col, lw=1, alpha=.5)
            ax.scatter(v, y + (.12 if mk == "o" else -.12), marker=mk, s=34, color=col, zorder=3, label=lab,
                       ec="white", lw=.5)
            ax.axvline(full[m], color=col, lw=.8, ls=":")
    axs[0].set_yticks(y); axs[0].set_yticklabels([o.replace(" (tuned XGBoost)", "").replace("XGBoost + ", "")
                                                  for o in order], fontsize=7.8)
    axs[0].set_xlabel("Balanced accuracy  (higher = better)"); axs[1].set_xlabel("Equalized Odds gap  (lower = fairer)")
    axs[0].set_title("Accuracy"); axs[1].set_title("Fairness")
    for ax in axs:
        ax.axhspan(y[0] - .45, y[0] + .45, color=FAIR, alpha=.07)
    axs[1].legend(loc="lower right", fontsize=7.5)
    panel(axs[0], "a", x=-0.62); panel(axs[1], "b", x=-0.08)
    fig.tight_layout()
    save(fig, "Q1_Fig09_ablation_forest")


# ------------------------------------------------------------------------------------------------ Fig: dumbbell
def fig_dumbbell():
    rows = []
    for at, slug in SETTINGS:
        a = T(slug, "ablation").set_index("Variant"); e = T(slug, "external").set_index("Model")
        ef = e.loc[[i for i in e.index if i.startswith("FairCKD")][0]]
        rows.append((at, a.loc["Unfair baseline (XGBoost)", "EOdds diff"], a.loc["FairCKD (full)", "EOdds diff"],
                     e.iloc[0]["EOdds diff"], ef["EOdds diff"],
                     a.loc["FairCKD (full)", "Balanced acc."] - a.loc["Unfair baseline (XGBoost)", "Balanced acc."],
                     ef["Balanced acc."] - e.iloc[0]["Balanced acc."]))
    d = pd.DataFrame(rows, columns=["at", "u", "f", "eu", "ef", "dba", "edba"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    y = np.arange(len(d))[::-1]
    for ax, (cu, cf, cd, title), L in zip(axs, (("u", "f", "dba", "Internal: NHANES 2017-18 (nested CV)"),
                                                ("eu", "ef", "edba", "External: NHANES 2021-23")), "ab"):
        for yi, (_, r) in zip(y, d.iterrows()):
            better = r[cf] < r[cu]
            ax.annotate("", xy=(r[cf], yi), xytext=(r[cu], yi),
                        arrowprops=dict(arrowstyle="-|>", color=C["green"] if better else C["red"], lw=1.6,
                                        shrinkA=4, shrinkB=4))
            ax.scatter(r[cu], yi, s=46, color=UNFAIR, zorder=3); ax.scatter(r[cf], yi, s=46, color=FAIR, zorder=3)
            ax.text(.66, yi, f"ΔBA {r[cd]:+.3f}", fontsize=7, va="center", color=C["grey"])
        ax.set_xlim(-.02, .74); ax.set_title(title, fontsize=9); ax.set_xlabel("Equalized Odds gap (lower = fairer)")
        ax.grid(axis="x", color="#EEEEEE"); panel(ax, L, x=-0.08 if L == "b" else -0.3)
    axs[0].set_yticks(y); axs[0].set_yticklabels(d["at"])
    axs[0].scatter([], [], color=UNFAIR, label="Unfair XGBoost"); axs[0].scatter([], [], color=FAIR, label="FairCKD")
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save(fig, "Q1_Fig10_dumbbell_internal_external")


# ------------------------------------------------------------------------------------------------ Fig: TPR heatmap
def fig_heatmap():
    blocks = []
    for slug, at in ((RACE, "Race/ethnicity"), (AGE, "Age group")):
        e = T(slug, "external").set_index("Model")
        tpr = e[[c for c in e.columns if c.startswith("TPR [")]]
        tpr.columns = [short(c[5:-1]) for c in tpr.columns]
        blocks.append((at, tpr))
    names = {"XGBoost (no mitigation)": "Unfair XGBoost", "XGBoost + Reweighing": "Reweighing",
             "XGBoost + Exponentiated Gradient (EOdds)": "Exp. Gradient",
             "FairCKD (tuned XGBoost + RW + group thresholds)": "FairCKD"}
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), gridspec_kw={"width_ratios": [5, 2.4], "wspace": 0.42})
    for ax, (at, t), L in zip(axs, blocks, "ab"):
        im = ax.imshow(t.values, cmap="YlGnBu", vmin=.3, vmax=.8, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if t.values[i, j] > .62 else C["dark"])
            rng = t.values[i].max() - t.values[i].min()
            ax.text(t.shape[1] - .45, i, f" range {rng:.2f}", va="center", fontsize=7, color=C["grey"])
        ax.set_xticks(range(t.shape[1])); ax.set_xticklabels(t.columns, rotation=25, ha="right")
        ax.set_yticks(range(t.shape[0])); ax.set_yticklabels([names.get(m, m) for m in t.index] if L == "a" else [])
        ax.set_title(at); ax.spines[:].set_visible(False); panel(ax, L, x=-0.32 if L == "a" else -0.08)
    cb = fig.colorbar(im, ax=axs, fraction=.025, pad=.11); cb.set_label("Sensitivity (TPR)", fontsize=8)
    fig.suptitle("CKD detection rate per group on the external NHANES 2021-23 cohort", fontsize=10,
                 fontweight="bold", y=1.04)
    save(fig, "Q1_Fig11_tpr_heatmap_external")


# ------------------------------------------------------------------------------------------------ Fig: decision curve
def net_benefit(p, y, pt):
    return np.array([((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t) for t in pt])


def fig_dca(nh, nh21):
    pt = np.arange(0.05, 0.51, 0.01)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    rng = np.random.default_rng(0)
    out = {}
    for ax, at, L in zip(axs, ("Age group", "Race/ethnicity"), "ab"):
        X, y, A = nh21.get(FS, at); y = y.values
        prev = y.mean()
        ax.plot(pt, prev - (1 - prev) * pt / (1 - pt), color=C["sky"], ls="--", lw=1.1, label="Treat all")
        ax.axhline(0, color=C["dark"], lw=.8, label="Treat none")
        for kind, col, lab in (("unfair", UNFAIR, "Unfair XGBoost"), ("fair", FAIR, "FairCKD")):
            b = P.load_bundle(nh, FS, at, kind)
            p = b["model"].predict_proba(b["preprocessor"].transform(X))[:, 1]
            nb = net_benefit(p, y, pt)
            boots = []
            for _ in range(200):
                i = rng.integers(0, len(y), len(y)); boots.append(net_benefit(p[i], y[i], pt))
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
            ax.fill_between(pt, lo, hi, color=col, alpha=.15, lw=0)
            ax.plot(pt, nb, color=col, lw=1.8, label=lab)
            out[(at, lab)] = dict(zip(np.round(pt, 2), nb))
        ax.set_ylim(-.02, prev + .02); ax.set_xlabel("Threshold probability $p_t$"); ax.set_title(f"{at}")
        panel(ax, L, x=-0.14)
    axs[0].set_ylabel("Net benefit"); axs[1].legend(fontsize=7.5)
    fig.suptitle("Decision curves on the external NHANES 2021-23 cohort (shaded: 95% bootstrap band)", fontsize=10,
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    save(fig, "Q1_Fig12_decision_curves")
    return out


# ------------------------------------------------------------------------------------------------ Fig: deployment
def fig_deploy():
    fig = plt.figure(figsize=(7.2, 8.6))
    ax = fig.add_axes([0, .815, 1, .18]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0.35, 2.4)
    items = [(0.1, "Notebooks\n01-05", "research\npipeline", C["sky"]), (2.1, "Model bundles", ".joblib\n(4 kinds × 8)", C["green"]),
             (4.1, "FastAPI", "/predict /explain\n/compare /fairness", C["orange"]),
             (6.1, "Database", "SQLite / PostgreSQL\npredictions table", C["purple"]),
             (8.1, "Clients", "website, Streamlit\napp, installable PWA", C["blue"])]
    for x, h, s_, col in items:
        ax.add_patch(FancyBboxPatch((x, .45), 1.75, 1.5, boxstyle="round,pad=0.04,rounding_size=0.12", fc=col,
                                    alpha=.16, ec=col, lw=1.4))
        ax.text(x + .875, 1.5, h, ha="center", va="center", fontweight="bold", fontsize=8.6)
        ax.text(x + .875, .85, s_, ha="center", va="center", fontsize=7.2)
    for x in (1.87, 3.87, 5.87, 7.87):
        ax.add_patch(FancyArrowPatch((x, 1.2), (x + .21, 1.2), arrowstyle="-|>", mutation_scale=11, lw=1.2))
    ax.text(0.05, 2.35, "(a)", fontsize=11, fontweight="bold", va="top")
    for (box, src, crop, L) in (([0.12, .43, .76, .37], "website.png", (150, 0, 1290, 790), "b"),
                                ([0.0, 0.0, .52, .41], "fair_vs_unfair_app.png", (380, 1085, 1325, 1900), "c"),
                                ([0.53, 0.06, .47, .33], "pwa.png", (66, 790, 1134, 1270), "d")):
        a = fig.add_axes(box); a.axis("off")
        a.imshow(Image.open(SHOTS / src).convert("RGB").crop(crop))
        if src == "website.png":
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, fill=False, ec="#BBBBBB", lw=.8))
        a.text(0, 1.01, f"({L})", transform=a.transAxes, fontsize=11, fontweight="bold", va="bottom")
    save(fig, "Q1_Fig14_deployment")


# ------------------------------------------------------------------------------------------------ Supplementary
def supp(nh, nh21):
    # S1 calibration
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, at, L in zip(axs, ("Age group", "Race/ethnicity"), "ab"):
        X, y, A = nh21.get(FS, at); y = y.values
        b = P.load_bundle(nh, FS, at, "fair"); p = b["model"].predict_proba(b["preprocessor"].transform(X))[:, 1]
        for g, col in zip(sorted(A.unique()), [C["blue"], C["orange"], C["green"], C["purple"], C["sky"]]):
            m = (A == g).values
            d = pd.DataFrame({"p": p[m], "y": y[m], "b": pd.qcut(p[m], 5, duplicates="drop")}).groupby("b", observed=True).mean()
            ax.plot(d.p, d.y, "o-", color=col, ms=4, label=f"{short(g)} (Brier {np.mean((p[m]-y[m])**2):.3f})")
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=.8); ax.set_xlim(0, .8); ax.set_ylim(0, .8)
        ax.set_xlabel("Mean predicted probability"); ax.set_title(at); ax.legend(fontsize=6.8); panel(ax, L, x=-0.14)
    axs[0].set_ylabel("Observed CKD rate")
    fig.tight_layout(); save(fig, "S1_calibration_external")
    # S2 McNemar heatmap (CKD patients only: change in sensitivity)
    rows = []
    for at, slug in SETTINGS:
        m = T(slug, "mcnemar"); m = m[(m.Patients_set == "CKD patients only") & (m.Group != "All")]
        for _, r in m.iterrows():
            rows.append((at, short(r.Group), r["p (exact)"]))
    d = pd.DataFrame(rows, columns=["att", "g", "p"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, at in enumerate([s[0] for s in SETTINGS]):
        sub = d[d.att == at].reset_index(drop=True)
        for j, r in sub.iterrows():
            v = -np.log10(max(r.p, 1e-12))
            ax.scatter(j, i, s=60 + 26 * min(v, 12), c=[[min(v, 12) / 12]], cmap="magma_r", vmin=0, vmax=1,
                       ec="k", lw=.3)
            ax.text(j, i + .32, r.g.replace(" Female", " F").replace(" Male", " M"), ha="center", fontsize=5.6)
    ax.set_yticks(range(len(SETTINGS))); ax.set_yticklabels([s[0] for s in SETTINGS]); ax.set_xticks([])
    ax.set_xlim(-.6, 11.6); ax.set_ylim(len(SETTINGS) - .4, -.6)
    ax.set_title("McNemar test on CKD patients, unfair vs FairCKD (size/colour: −log10 p)")
    save(fig, "S2_mcnemar_bubble")
    # S3 radar: 2021-23 race fairness profile
    e = T(RACE, "external").set_index("Model")
    metrics = ["Balanced acc.", "AUC", "Recall", "EOpp diff", "EOdds diff", "DP diff"]
    lab = ["Balanced acc.", "AUC", "Recall", "1 − EOpp gap", "1 − EOdds gap", "1 − DP gap"]
    ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(4.6, 4.2)); ax = fig.add_subplot(polar=True)
    for (mname, r), col in zip(e.iterrows(), [UNFAIR, C["green"], C["orange"], FAIR]):
        v = [r[m] if "diff" not in m else 1 - r[m] for m in metrics]; v += v[:1]
        ax.plot(ang, v, color=col, lw=1.5, label=mname.split(" (")[0].replace("XGBoost + ", "")); ax.fill(ang, v, color=col, alpha=.06)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylim(.5, 1); ax.set_yticks([.6, .7, .8, .9])
    ax.tick_params(axis="y", labelsize=6); ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.35, 1.12))
    ax.set_title("Race/ethnicity, NHANES 2021-23 (outer = better)", fontsize=9, pad=18)
    save(fig, "S3_radar_external_race")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--deploy" in sys.argv:          # only the deployment figure (no model loading)
        fig_deploy(); sys.exit()
    if "--pipeline" in sys.argv:        # only the FairCKD pipeline figure
        fig_pipeline(load("nhanes")); sys.exit()
    nh, nh21 = load("nhanes"), load_nhanes_2021()
    fig_pipeline(nh); fig_confusion(); fig_roc(); fig_ablation(); fig_dumbbell(); fig_heatmap()
    dca = fig_dca(nh, nh21); fig_deploy(); supp(nh, nh21)
    pd.Series({f"{k[0]} | {k[1]} | pt={t}": v for k, d in dca.items() for t, v in d.items() if t in (0.1, 0.2, 0.3)}
              ).round(4).to_csv(OUT.parent / "Tables" / "Q1_decision_curve_points.csv", header=["Net benefit"])
