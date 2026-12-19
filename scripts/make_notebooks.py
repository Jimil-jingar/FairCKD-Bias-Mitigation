# Run from the repository root:  python scripts/make_notebooks.py [--no-run]
"""Build the five research notebooks in notebooks/ and execute them so the outputs are saved.
01-02 and 04-05 read saved results (fast); 03 trains the proposed model live (about 1-2 minutes)."""
import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"

SETUP = """import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
OLD = ROOT / "results"                 # original experiments (as in the submitted paper)
NEW = ROOT / "results" / "upgrade10"   # upgrade-10 evaluation
RACE = "nhanes__race-ethnicity__routine-blood-tests"
"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def nb01():
    return [
        md("""# 01 · Exploratory data analysis
**FairCKD - Fairness-aware machine learning for chronic kidney disease (CKD) diagnosis**

Datasets: UCI CKD (400 patients), NHANES 2015-16 and 2017-18 (US national survey, training) and
**NHANES 2021-23 (external test set, never used for training)**.

CKD label (KDIGO): **eGFR < 60 mL/min/1.73 m² (CKD-EPI 2021, race-free) or urine ACR ≥ 30 mg/g**.
The label inputs (creatinine, ACR, eGFR) are *never* model features, so the model must detect CKD from
routine blood tests only."""),
        code(SETUP),
        md("## 1. Load the three datasets"),
        code("""from fairckd.data import load, group_summary
from fairckd.nhanes2021 import load_nhanes_2021, cohort_comparison
uci, nh = load("uci"), load("nhanes")
nh21 = load_nhanes_2021()
for s in (uci, nh, nh21):
    print(f"{s.name:45s} rows={len(s.df):5d}  CKD prevalence={s.df[s.target].mean():.1%}")"""),
        md("## 2. Cohort comparison (training cohort vs. external 2021-23 cohort)"),
        code("cohort_comparison(nh, nh21)"),
        md("""**Data cleaning / bridging for 2021-23.** The CDC changed the urine-albumin assay and the chemistry
analyser in 2021-23, so the CDC bridging equations are applied, e.g.

$$\\text{Albumin}_{old} = -1.643 + 1.189 \\times \\text{Albumin}_{new}$$

Blood pressure in 2021-23 is oscillometric only (no auscultatory readings)."""),
        code("""from fairckd.nhanes2021 import ALBUMIN_BRIDGE, BIOPRO_BRIDGE
d = nh21.df
print("Albumin bridge (intercept, slope):", ALBUMIN_BRIDGE)
print("Chemistry bridges:", BIOPRO_BRIDGE)
print("Patients whose CKD label changes because of bridging:", int((d["ckd"] != d["ckd_unbridged"]).sum()))"""),
        md("## 3. Sensitive groups and CKD prevalence (NHANES, race/ethnicity)"),
        code("""fs = list(nh.feature_sets)[0]
X, y, A = nh.get(fs, "Race/ethnicity")
group_summary(X, y, A)"""),
        code("""ax = (pd.crosstab(A, y, normalize="index")[1] * 100).sort_values().plot.barh(color="#4C72B0", figsize=(7, 3))
ax.set_xlabel("CKD prevalence (%)"); ax.set_title("CKD prevalence by race/ethnicity (NHANES 2017-18)"); plt.tight_layout()"""),
        md("## 4. Missing values"),
        code("""miss = X.isna().mean().mul(100).round(1).rename(nh.label).sort_values(ascending=False)
miss[miss > 0].to_frame("missing %")"""),
        md("## 5. Correlation heatmap (routine blood tests + CKD label)"),
        code("""C = pd.concat([X, y.rename("CKD")], axis=1).corr()
C.index = C.columns = [nh.label(c) for c in C.columns]
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C))); ax.set_xticklabels(C.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(C))); ax.set_yticklabels(C.columns, fontsize=8)
fig.colorbar(im, shrink=0.7); ax.set_title("Correlation heatmap - NHANES routine blood tests"); plt.tight_layout()"""),
        md("## 6. Feature distributions: CKD vs. no CKD"),
        code("""top = C["CKD"].drop("CKD").abs().sort_values(ascending=False).index[:6]
inv = {nh.label(c): c for c in X.columns}
fig, axs = plt.subplots(2, 3, figsize=(12, 6))
for ax, f in zip(axs.flat, top):
    for lab, col in ((0, "#4C72B0"), (1, "#DD8452")):
        ax.hist(X.loc[y == lab, inv[f]].dropna(), bins=30, alpha=.6, density=True, color=col, label=["No CKD", "CKD"][lab])
    ax.set_title(f, fontsize=9)
axs.flat[0].legend(); plt.tight_layout()"""),
        md("## 7. Class imbalance → SMOTE and stratified K-fold"),
        code("""from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
Xf = X.fillna(X.median())
Xs, ys = SMOTE(random_state=42).fit_resample(Xf, y)
print("Before SMOTE:", dict(Counter(y)), " After SMOTE:", dict(Counter(ys)))
for i, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    print(f"fold {i+1}: train {len(tr)}  test {len(te)}  CKD in test {y.iloc[te].mean():.1%}")"""),
        md("""**Take-away.** CKD prevalence differs strongly between groups (e.g. Black patients and elderly patients),
which is the root of the fairness - accuracy trade-off analysed in notebooks 03-05."""),
    ]


def nb02():
    return [
        md("""# 02 · Baselines and bias mitigation
Seven classifiers (LR, KNN, SVM, NB, DT, RF, XGBoost) are trained with repeated stratified 5-fold CV, audited
with five fairness metrics, and then eight mitigation methods are compared. These are the **original
experiments** (`results/`, as in the submitted paper)."""),
        code(SETUP),
        code("""import joblib
R = joblib.load(OLD / RACE / "results.joblib")
print(R["config"])"""),
        md("## 1. Baseline performance of the 7 models"),
        code('R["baseline_performance"]'),
        md("## 2. Baseline fairness audit (gap between groups; 0 = perfectly fair)"),
        code('R["baseline_fairness"]'),
        code('display(Image(OLD / RACE / "figures" / "04_sensitivity_by_group.png", width=800))'),
        md("""**Bias.** Accuracy is good overall, but the sensitivity (share of CKD patients detected) differs between
race/ethnicity groups: some groups' CKD patients are missed more often."""),
        md("## 3. Eight mitigation methods"),
        code('R["mitigation"]'),
        code('display(Image(OLD / RACE / "figures" / "06_mitigation.png", width=800))'),
        code('display(Image(OLD / RACE / "figures" / "07_tradeoff.png", width=800))'),
        md("## 4. FairCKD-Select (fairest model within an accuracy budget)"),
        code('R["select"]'),
        code('display(Image(OLD / RACE / "figures" / "13_pareto_select.png", width=700))'),
        md("## 5. Label bias: race-based (2009) vs race-free (2021) eGFR"),
        code('R["label_bias"]'),
    ]


def nb03():
    return [
        md("""# 03 · Proposed model: FairCKD (live)
**FairCKD = Optuna-tuned XGBoost + Reweighing + deterministic group-wise thresholds.**

* **Reweighing** gives each (group, label) cell the weight $w(a,y)=\\frac{P(A=a)\\,P(Y=y)}{P(A=a,Y=y)}$.
* **Group thresholds**: for every group $a$, $t_a=\\max\\{t : TPR_a(t) \\ge TPR_{overall}(t_{global})\\}$, learned on
  out-of-fold training scores. Unlike Fairlearn's ThresholdOptimizer it is **deterministic**: the same patient
  always gets the same answer.
* **Optuna** (TPE) tunes the XGBoost hyper-parameters inside the training folds only (nested, no leakage).

This notebook trains it **live** on NHANES (race/ethnicity) with fast settings (≈1-2 minutes)."""),
        code(SETUP + "import time\nT0 = time.perf_counter()"),
        code("""from fairckd.data import load
from fairckd import proposed as P
nh = load("nhanes"); fs = list(nh.feature_sets)[0]
X, y, A = nh.get(fs, "Race/ethnicity")
print(fs, "|", X.shape, "| CKD", f"{y.mean():.1%}")"""),
        md("## 1. Unfair baseline vs FairCKD (5-fold CV, same folds)"),
        code("""from fairckd.mitigation import BASELINE
rows = {}
for name, method in [("Unfair XGBoost", BASELINE), ("XGBoost + group thresholds", P.GROUP_T),
                     ("FairCKD (RW + group thresholds)", P.RW_GROUP_T)]:
    res, preds, tm = P.cross_validate_ext(X, y, A, "XGBoost", method, n_splits=5, n_repeats=1, threshold=nh.threshold)
    rows[name] = res.iloc[0]; print(f"{name:35s} done in {tm['fit+predict s / fold']:.1f} s/fold")
cmp = pd.DataFrame(rows).T[["Balanced acc.", "Accuracy", "Recall", "AUC", "EOpp diff", "EOdds diff", "DP diff"]].astype(float).round(3)
cmp"""),
        code("""ax = cmp[["Balanced acc.", "EOdds diff"]].plot.bar(figsize=(8, 3.5), rot=0, color=["#4C72B0", "#C44E52"])
ax.set_title("Accuracy kept, bias gap (EOdds) reduced"); ax.set_ylabel("score"); plt.tight_layout()"""),
        md("## 2. Train the deployable FairCKD model (Optuna, 5 trials for the live demo)"),
        code("""fair = P.train_bundle(nh, fs, "Race/ethnicity", kind="fair", n_trials=5, save=False)
print("Tuned XGBoost parameters:", fair["tuned_params"])
print("Global threshold:", round(fair["threshold"], 3))
pd.Series(fair["group_thresholds"], name="threshold per group").round(3).to_frame()"""),
        md("## 3. Save it as .joblib and reload (this is what the API and app use)"),
        code("""import joblib
out = ROOT / "models" / "upgrade10" / "notebook_demo"; out.mkdir(parents=True, exist_ok=True)
path = out / "fairckd_race_live.joblib"; joblib.dump(fair, path)
b = joblib.load(path)
print("saved:", path.relative_to(ROOT), f"({path.stat().st_size/1024:.0f} KB)")"""),
        md("## 4. One patient, two models"),
        code("""unfair = P.load_bundle(nh, fs, "Race/ethnicity", "unfair")
patient = X.iloc[(y == 1).values.nonzero()[0][3]].to_dict()
group = A[(y == 1).values][A[(y == 1).values].index[3]]
for bb in (unfair, b):
    r = P.predict_ext(bb, patient, group=group, explain=False)
    print(f"{r['model']:45s} p={r['probability']:.3f} threshold={r['threshold']:.3f} -> {'CKD' if r['ckd'] else 'no CKD'}")"""),
        code('print(f"Notebook ran in {time.perf_counter() - T0:.0f} s")'),
    ]


def nb04():
    return [
        md("""# 04 · Evaluation
Nested CV (Optuna inside training folds), fairness metrics, confusion matrices, group ROC-AUC with 95%
bootstrap CIs, McNemar test, and **external validation on NHANES 2021-23**.

*Preliminary: 1 CV repeat (final run: 5 repeats).*"""),
        code(SETUP),
        md("## 1. Summary over all 8 settings"),
        code('pd.read_csv(NEW / "SUMMARY.csv")'),
        md("## 2. Race/ethnicity: confusion matrix per group"),
        code('T = lambda n, s=RACE: pd.read_csv(NEW / s / "tables" / f"{n}.csv")\nT("confusion")'),
        md("## 3. ROC-AUC per group with 95% bootstrap CI"),
        code('T("group_auc").round(3)'),
        code('display(Image(NEW / RACE / "figures" / "roc_by_group.png", width=800))'),
        md("""## 4. McNemar test (FairCKD vs unfair model, same patients)
$\\chi^2 = \\frac{(|b-c|-1)^2}{b+c}$, b/c = patients only one model classifies correctly."""),
        code('T("mcnemar").drop(columns="Patients_set").round(4)'),
        md("## 5. External validation: NHANES 2021-23 (never seen in training)"),
        code('T("external").round(3)'),
        code('T("external_group_auc").round(3)'),
        md("""**Honest reading.** On race/ethnicity FairCKD halves the CV equalised-odds gap (0.279 → 0.145) at a
1.4-point balanced-accuracy cost; on 2021-23 the unfair model's gap is smaller (0.131) and FairCKD gives 0.117.
For age-based groups the gap shrinks strongly but balanced accuracy falls (≈ 9 points): CKD prevalence differs
greatly with age, so equal detection costs accuracy - a fairness-accuracy trade-off, not a free win."""),
    ]


def nb05():
    return [
        md("""# 05 · Explainability, ablation, time and error analysis"""),
        code(SETUP),
        code('T = lambda n, s=RACE: pd.read_csv(NEW / s / "tables" / f"{n}.csv")'),
        md("## 1. Ablation: what each component contributes"),
        code('T("ablation")[["Variant", "Balanced acc.", "AUC", "EOdds diff", "Δ Bal. acc. vs full", "Δ EOdds vs full"]].round(3)'),
        code('display(Image(NEW / RACE / "figures" / "ablation.png", width=800))'),
        md("## 2. Training and prediction time"),
        code('T("timing")'),
        md("## 3. Group-wise error analysis"),
        code('T("group_errors").round(3)'),
        md("### Who does the model still miss? (missed CKD patients vs detected ones)"),
        code('T("missed_profile").round(2)'),
        md("## 4. SHAP: global and by group"),
        code("""import joblib
R = joblib.load(OLD / RACE / "results.joblib")
R["shap_by_group"].round(3)"""),
        code('display(Image(OLD / RACE / "figures" / "09_shap_summary.png", width=700))\ndisplay(Image(OLD / RACE / "figures" / "10_shap_by_group.png", width=800))'),
        md("## 5. SHAP for one patient with the deployed FairCKD model"),
        code("""from fairckd.data import load
from fairckd import proposed as P
nh = load("nhanes"); fs = list(nh.feature_sets)[0]
X, y, A = nh.get(fs, "Race/ethnicity")
fair = P.load_bundle(nh, fs, "Race/ethnicity", "fair")
i = (y == 1).values.nonzero()[0][0]
r = P.predict_ext(fair, X.iloc[i].to_dict(), group=A.iloc[i])
print(f"p(CKD)={r['probability']:.3f}  threshold={r['threshold']:.3f}  group={r['group']}")
import shap; shap.plots.waterfall(r["shap"], max_display=10)"""),
        md("## 6. LIME vs SHAP agreement"),
        code('R["lime_shap_agreement"]'),
    ]


BOOKS = {"01_EDA": nb01, "02_baselines": nb02, "03_proposed_model": nb03, "04_evaluation": nb04,
         "05_SHAP_ablation": nb05}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--no-run", action="store_true"); ap.add_argument("--only")
    a = ap.parse_args()
    NB.mkdir(exist_ok=True)
    from nbclient import NotebookClient
    for name, f in BOOKS.items():
        if a.only and a.only not in name:
            continue
        nb = nbf.v4.new_notebook(cells=f(), metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                     "language": "python"}})
        if not a.no_run:
            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
        nbf.write(nb, NB / f"{name}.ipynb")
        print("wrote", name, flush=True)
