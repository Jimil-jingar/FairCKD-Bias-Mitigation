"""upgrade-10 - evaluation and analysis runner for one (dataset, feature set, attribute) configuration.

Writes results/upgrade10/<experiment>/: tables/*.csv, figures/*.png, results.joblib
  ablation.csv            FairCKD (full) and the model with one component removed, plus reference methods
  group_auc.csv           ROC-AUC per group with bootstrap 95% CI (unfair baseline vs FairCKD, out-of-fold)
  confusion.csv           confusion matrix overall and per group (both models)
  mcnemar.csv             McNemar unfair vs FairCKD overall / per group / CKD patients only
  group_errors.csv        error analysis per group;  missed_profile.csv  who is missed in each group
  timing.csv              training time per fold and prediction latency per patient
  external*.csv           NHANES 2021-23 (models trained on all of NHANES 2017-18), NHANES only
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import proposed as P
from . import stats as S
from .data import ROOT
from .fairness import fairness_report, reweighing_weights
from .mitigation import BASELINE, EXPGRAD, REWEIGH, THRESH
from .pipeline import slug

OUT = ROOT / "results" / "upgrade10"
FULL, UNFAIR = "FairCKD (full)", "Unfair baseline (XGBoost)"


def variants(n_trials):
    tw = {"n_trials": n_trials, "sample_weight_fn": reweighing_weights}
    tu = {"n_trials": n_trials}
    return [
        (FULL, P.TUNED, P.RW_GROUP_T, tw),
        ("w/o Optuna tuning", "XGBoost", P.RW_GROUP_T, None),
        ("w/o Reweighing", P.TUNED, P.GROUP_T, tu),
        ("w/o Group thresholds", P.TUNED, REWEIGH, tw),
        ("w/o All mitigation (tuned XGBoost)", P.TUNED, BASELINE, tu),
        (UNFAIR, "XGBoost", BASELINE, None),
        ("Stacking + RW + group thresholds", P.STACK, P.RW_GROUP_T, None),
        ("Stacking ensemble (no mitigation)", P.STACK, BASELINE, None),
        ("XGBoost + Exp. Gradient", "XGBoost", EXPGRAD, None),
        ("XGBoost + Threshold Opt. (randomised)", "XGBoost", THRESH, None),
    ]


def _bundle(spec, fs, at, kind, n_trials, log):
    b = P.load_bundle(spec, fs, at, kind)
    return b if b is not None else P.train_bundle(spec, fs, at, kind, n_trials=n_trials, log=log)


def _scores(b, X):
    return b["model"].predict_proba(b["preprocessor"].transform(X[b["features"]]))[:, 1]


def _decide(b, s, A):
    if b.get("group_thresholds"):
        return P.apply_group_thresholds(s, A, b["group_thresholds"], b["threshold"])
    return (s >= b["threshold"]).astype(int)


def run_upgrade(spec, fs, at, repeats=1, n_trials=10, external=None, out_dir=None, log=print) -> dict:
    t0 = time.time()
    X, y, A = spec.get(fs, at)
    thr, proxy = spec.threshold, spec.proxy_cols.get(at, [])
    out = Path(out_dir or OUT / slug(spec, fs, at))
    (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(parents=True, exist_ok=True)
    R = {"config": {"Dataset": spec.name, "Feature set": fs, "Attribute": at, "Patients": len(y),
                    "CV": f"stratified 5-fold x {repeats} repeat(s); Optuna {n_trials} trials inside every training fold"}}
    cache, rows, preds = {}, [], {}
    for name, model, method, tune in variants(n_trials):
        res, pp, tim = P.cross_validate_ext(X, y, A, model, method, n_repeats=repeats, threshold=thr, proxy_cols=proxy,
                                            tune=tune, cache=cache)
        m = res.mean(numeric_only=True)
        preds[name] = pp[0]
        rows.append({"Variant": name, "Model": model, "Method": method, "Balanced acc.": m["Balanced acc."],
                     "Accuracy": m["Accuracy"], "Recall": m["Recall"], "AUC": m["AUC"], "EOpp diff": m["EOpp diff"],
                     "EOdds diff": m["EOdds diff"], "DP diff": m["DP diff"], "Train s / fold": tim["fit+predict s / fold"]})
        log(f"      {name:40s} bal.acc {m['Balanced acc.']:.3f}  EOdds {m['EOdds diff']:.3f}  {tim['fit+predict s / fold']:.1f} s/fold")
    ab = pd.DataFrame(rows)
    full = ab.set_index("Variant").loc[FULL]
    ab["Δ Bal. acc. vs full"] = ab["Balanced acc."] - full["Balanced acc."]
    ab["Δ EOdds vs full"] = ab["EOdds diff"] - full["EOdds diff"]
    R["ablation"] = ab.round(4)

    (pu, su), (pf, sf) = preds[UNFAIR], preds[FULL]
    R["group_auc"] = pd.concat([S.group_auc(y, su, A).assign(Model=UNFAIR), S.group_auc(y, sf, A).assign(Model=FULL)])
    R["roc_points"] = pd.concat([S.roc_points(y, su, A).assign(Model=UNFAIR), S.roc_points(y, sf, A).assign(Model=FULL)])
    R["confusion"] = pd.concat([S.confusion_by_group(y, pu, A).assign(Model=UNFAIR),
                                S.confusion_by_group(y, pf, A).assign(Model=FULL)])
    R["mcnemar"] = pd.concat([S.mcnemar_by_group(y, pu, pf, A).assign(Patients_set="all patients"),
                              S.mcnemar_by_group(y, pu, pf, A, only_label=1).assign(Patients_set="CKD patients only")])
    R["group_errors"] = pd.concat([S.error_analysis(y, pu, A).assign(Model=UNFAIR),
                                   S.error_analysis(y, pf, A).assign(Model=FULL)])
    R["missed_profile"] = pd.concat([S.missed_profile(X, y, pu, A, spec.labels).assign(Model=UNFAIR),
                                     S.missed_profile(X, y, pf, A, spec.labels).assign(Model=FULL)])

    log("      deployable models + timing")
    B = {k: _bundle(spec, fs, at, k, n_trials, log) for k in P.KINDS}
    tim = []
    sample = X.sample(min(200, len(X)), random_state=0)
    for k, b in B.items():
        vals = [r.to_dict() for _, r in sample.iterrows()]
        t1 = time.perf_counter(); [P.predict_ext(b, v, explain=False) for v in vals]
        ms = 1000 * (time.perf_counter() - t1) / len(vals)
        t1 = time.perf_counter(); [P.predict_ext(b, v, explain=True) for v in vals[:10]]
        ms_x = 1000 * (time.perf_counter() - t1) / 10
        tim.append({"Model": b["model_name"], "Training time, all patients (s)": b["train_seconds"],
                    "Prediction per patient (ms)": ms, "Prediction + SHAP per patient (ms)": ms_x})
    R["timing"] = pd.DataFrame(tim).round(2)

    if external is not None:
        log(f"      external test: {external.name}")
        Xe, ye, Ae = external.get(fs, at)
        er, sc, dec = [], {}, {}
        for k, b in B.items():
            s = _scores(b, Xe); d = _decide(b, s, Ae.values); sc[k], dec[k] = s, d
            r = fairness_report(ye, d, Ae, s)
            er.append({"Model": b["model_name"], **{c: r[c] for c in ["Balanced acc.", "Accuracy", "Recall", "AUC",
                                                                       "EOpp diff", "EOdds diff", "DP diff"]},
                       **{c: r[c] for c in r if c.startswith("TPR [")}})
        R["external"] = pd.DataFrame(er).round(4)
        R["external_group_auc"] = pd.concat([S.group_auc(ye, sc[k], Ae).assign(Model=B[k]["model_name"]) for k in ("unfair", "fair")])
        R["external_confusion"] = pd.concat([S.confusion_by_group(ye, dec[k], Ae).assign(Model=B[k]["model_name"]) for k in ("unfair", "fair")])
        R["external_mcnemar"] = S.mcnemar_by_group(ye, dec["unfair"], dec["fair"], Ae)

    for k, v in R.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / "tables" / f"{k}.csv", index=False)
    _figures(R, out / "figures")
    R["runtime_min"] = round((time.time() - t0) / 60, 1)
    joblib.dump(R, out / "results.joblib")
    log(f"Done in {R['runtime_min']} min -> {out}")
    return R


def _figures(R, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ab = R["ablation"].iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.45 * len(ab) + 1.5), sharey=True)
    ax[0].barh(ab.Variant, ab["Balanced acc."], color="#0F766E"); ax[0].set_xlabel("Balanced accuracy (higher = better)")
    ax[0].set_xlim(max(0, ab["Balanced acc."].min() - 0.1), 1)
    ax[1].barh(ab.Variant, ab["EOdds diff"], color="#9F1D35"); ax[1].set_xlabel("Equalized Odds gap (lower = fairer)")
    fig.suptitle("Ablation of FairCKD"); fig.tight_layout(); fig.savefig(d / "ablation.png", dpi=200); plt.close(fig)
    rp = R["roc_points"]
    models = list(dict.fromkeys(rp.Model))
    fig, ax = plt.subplots(1, len(models), figsize=(5.5 * len(models), 5))
    for a, m in zip(np.atleast_1d(ax), models):
        auc = R["group_auc"][R["group_auc"].Model == m].set_index("Group")["AUC"]
        for g, d_ in rp[rp.Model == m].groupby("Group"):
            a.plot(d_.FPR, d_.TPR, lw=2.2 if g == "All" else 1.4, ls="--" if g == "All" else "-",
                   label=f"{g} (AUC {auc.get(g, np.nan):.3f})")
        a.plot([0, 1], [0, 1], color="grey", lw=0.8); a.set_title(m); a.set_xlabel("False-positive rate")
        a.set_ylabel("Sensitivity"); a.legend(fontsize=7, loc="lower right")
    fig.suptitle("ROC curve per group (out-of-fold)"); fig.tight_layout(); fig.savefig(d / "roc_by_group.png", dpi=200)
    plt.close(fig)
