"""upgrade-10 - evaluation statistics.

* confusion matrices overall and per group
* ROC-AUC per group with stratified bootstrap 95% confidence intervals (+ ROC curve points)
* McNemar test (McNemar 1947): do two models make different errors on the SAME patients? Exact binomial
  version on the discordant pairs (recommended when they are few), plus the continuity-corrected chi-square
* group-wise error analysis: who is missed (false negatives) and who is falsely flagged, per group,
  and how missed CKD patients differ from detected ones (standardised mean difference per feature)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import roc_auc_score, roc_curve

from . import SEED


def confusion_by_group(y, pred, A) -> pd.DataFrame:
    y, pred, A = np.asarray(y), np.asarray(pred), np.asarray(A).astype(str)
    rows = []
    for g in [*sorted(np.unique(A)), "All"]:
        m = np.ones(len(y), bool) if g == "All" else A == g
        yy, pp = y[m], pred[m]
        tp, fn = int(((yy == 1) & (pp == 1)).sum()), int(((yy == 1) & (pp == 0)).sum())
        fp, tn = int(((yy == 0) & (pp == 1)).sum()), int(((yy == 0) & (pp == 0)).sum())
        rows.append({"Group": g, "Patients": int(m.sum()), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                     "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                     "Specificity": tn / (tn + fp) if tn + fp else np.nan,
                     "PPV": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan})
    return pd.DataFrame(rows)


def group_auc(y, proba, A, n_boot=1000, seed=SEED) -> pd.DataFrame:
    """AUC per group (and overall) with a stratified bootstrap 95% CI (CKD and non-CKD resampled separately)."""
    y, s, A = np.asarray(y), np.asarray(proba, float), np.asarray(A).astype(str)
    rng = np.random.default_rng(seed)
    rows = []
    for g in [*sorted(np.unique(A)), "All"]:
        m = np.ones(len(y), bool) if g == "All" else A == g
        yy, ss = y[m], s[m]
        if len(np.unique(yy)) < 2:
            rows.append({"Group": g, "Patients": int(m.sum()), "CKD cases": int(yy.sum()), "AUC": np.nan,
                         "95% CI low": np.nan, "95% CI high": np.nan}); continue
        pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
        boots = [roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                               np.r_[ss[rng.choice(pos, len(pos))], ss[rng.choice(neg, len(neg))]])
                 for _ in range(n_boot)]
        rows.append({"Group": g, "Patients": int(m.sum()), "CKD cases": int(yy.sum()), "AUC": roc_auc_score(yy, ss),
                     "95% CI low": float(np.percentile(boots, 2.5)), "95% CI high": float(np.percentile(boots, 97.5))})
    return pd.DataFrame(rows)


def roc_points(y, proba, A) -> pd.DataFrame:
    y, s, A = np.asarray(y), np.asarray(proba, float), np.asarray(A).astype(str)
    out = []
    for g in [*sorted(np.unique(A)), "All"]:
        m = np.ones(len(y), bool) if g == "All" else A == g
        if len(np.unique(y[m])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y[m], s[m])
        out.append(pd.DataFrame({"Group": g, "FPR": fpr, "TPR": tpr}))
    return pd.concat(out, ignore_index=True)


def mcnemar(y, pred_a, pred_b) -> dict:
    """b = patients A gets right and B gets wrong, c = the reverse. H0: b = c (same error rate)."""
    y, a, b_ = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    ra, rb = a == y, b_ == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    n = b + c
    p_exact = binomtest(b, n, 0.5).pvalue if n else 1.0
    stat = (abs(b - c) - 1) ** 2 / n if n else 0.0
    return {"A right, B wrong (b)": b, "A wrong, B right (c)": c, "Discordant": n,
            "Chi2 (cont. corr.)": stat, "p (chi2)": float(chi2.sf(stat, 1)) if n else 1.0, "p (exact)": float(p_exact)}


def mcnemar_by_group(y, pred_a, pred_b, A, only_label=None) -> pd.DataFrame:
    """McNemar overall and per group. only_label=1 restricts to CKD patients (tests a change in sensitivity)."""
    y, a, b, A = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b), np.asarray(A).astype(str)
    rows = []
    for g in [*sorted(np.unique(A)), "All"]:
        m = np.ones(len(y), bool) if g == "All" else A == g
        if only_label is not None:
            m &= y == only_label
        rows.append({"Group": g, "Patients": int(m.sum()), **mcnemar(y[m], a[m], b[m])})
    return pd.DataFrame(rows)


def error_analysis(y, pred, A) -> pd.DataFrame:
    """Error counts and rates per group: how many CKD patients are missed, how many healthy are falsely flagged,
    and each group's share of all missed cases compared with its share of all CKD cases."""
    cm = confusion_by_group(y, pred, A)
    tot_fn = cm.loc[cm.Group == "All", "FN"].iloc[0]
    tot_ckd = cm.loc[cm.Group == "All", ["TP", "FN"]].sum(axis=1).iloc[0]
    cm["Missed CKD (FNR)"] = cm.FN / (cm.TP + cm.FN)
    cm["False alarms (FPR)"] = cm.FP / (cm.FP + cm.TN)
    cm["Share of CKD cases (%)"] = 100 * (cm.TP + cm.FN) / tot_ckd
    cm["Share of missed cases (%)"] = 100 * cm.FN / tot_fn if tot_fn else np.nan
    cm["Over-represented in misses"] = cm["Share of missed cases (%)"] - cm["Share of CKD cases (%)"]
    return cm[["Group", "Patients", "TP", "FN", "FP", "TN", "Missed CKD (FNR)", "False alarms (FPR)",
               "Share of CKD cases (%)", "Share of missed cases (%)", "Over-represented in misses"]]


def missed_profile(X, y, pred, A, labels=None, top=5) -> pd.DataFrame:
    """For each group: features that differ most between MISSED CKD patients (FN) and DETECTED ones (TP)
    (standardised mean difference). Shows what kind of CKD patient the model fails to see in each group."""
    labels = labels or {}
    y, pred, A = np.asarray(y), np.asarray(pred), np.asarray(A).astype(str)
    sd = X.std().replace(0, np.nan)
    rows = []
    for g in sorted(np.unique(A)):
        fn = (A == g) & (y == 1) & (pred == 0)
        tp = (A == g) & (y == 1) & (pred == 1)
        if fn.sum() < 3 or tp.sum() < 3:
            continue
        smd = ((X[fn].mean() - X[tp].mean()) / sd).dropna()
        for f in smd.abs().sort_values(ascending=False).index[:top]:
            rows.append({"Group": g, "Missed": int(fn.sum()), "Detected": int(tp.sum()), "Feature": labels.get(f, f),
                         "Mean (missed)": X.loc[fn, f].mean(), "Mean (detected)": X.loc[tp, f].mean(), "SMD": smd[f]})
    return pd.DataFrame(rows)
