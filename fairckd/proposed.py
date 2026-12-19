"""upgrade-10 - the proposed deployable FairCKD model and its building blocks.

* Stacking ensemble (Wolpert 1992): Logistic Regression, Random Forest, XGBoost and Naive Bayes as base learners,
  a logistic-regression meta-learner on their out-of-fold probabilities.
* Optuna tuning (Akiba et al. 2019, TPE sampler) of XGBoost on inner cross-validation of the TRAINING data only.
  Objective = balanced accuracy - fairness_weight x Equalized Odds gap (fairness_weight = 0: accuracy only).
* Deterministic group-wise thresholds. Fairlearn's ThresholdOptimizer (Hardt et al. 2016) is randomised: two
  identical patients can get different decisions. Here every group gets ONE fixed cut-off, learned on out-of-fold
  training scores: the highest threshold at which the group's sensitivity reaches the target sensitivity
  (the overall sensitivity of the single-threshold model). Equal opportunity, reproducible decisions.
* FairCKD (proposed) = tuned XGBoost + Reweighing (pre-processing) + deterministic group thresholds (post-processing).
* Exponentiated Gradient (Agarwal et al. 2018) as a deployable fairness-constrained model.

`fit_predict_ext` / `cross_validate_ext` add the new methods to the existing evaluation protocol;
`train_bundle` / `predict_ext` build and use saved models for the app and the API.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

from . import SEED
from .data import ROOT
from .diagnosis import reference_patients
from .fairness import fairness_report, reweighing_weights
from .mitigation import BASELINE, fit_predict
from .models import make_classifier, register_classifier
from .preprocessing import make_preprocessor

STACK = "Stacking ensemble"
TUNED = "XGBoost (Optuna-tuned)"
GROUP_T = "Group thresholds (deterministic)"
RW_GROUP_T = "Reweighing + group thresholds"
NEW_METHODS = [GROUP_T, RW_GROUP_T]
MODEL_DIR = ROOT / "models" / "upgrade10"
KINDS = {"unfair": "XGBoost (no mitigation)", "reweighing": "XGBoost + Reweighing",
         "expgrad": "XGBoost + Exponentiated Gradient (EOdds)", "fair": "FairCKD (tuned XGBoost + RW + group thresholds)"}

XGB_BASE = dict(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
                eval_metric="logloss", random_state=SEED, n_jobs=1, verbosity=0)
_TUNED_PARAMS = dict(XGB_BASE)


def make_stacking():
    base = [("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
            ("rf", RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
            ("xgb", XGBClassifier(**XGB_BASE)),
            ("nb", GaussianNB())]
    return StackingClassifier(base, final_estimator=LogisticRegression(max_iter=2000, random_state=SEED),
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED), stack_method="predict_proba", n_jobs=1)


def set_tuned_params(params: dict):
    """Parameters used by make_classifier(TUNED) from now on."""
    _TUNED_PARAMS.clear(); _TUNED_PARAMS.update(XGB_BASE | params)


register_classifier(STACK, make_stacking)
register_classifier(TUNED, lambda: XGBClassifier(**_TUNED_PARAMS))


# --------------------------------------------------------------------------------------------- helpers
def _t(threshold, y):
    return float(np.mean(y)) if threshold == "prevalence" else float(threshold)


def _key(y, A, n=5):
    k = pd.Series(np.asarray(A)).astype(str) + "_" + pd.Series(np.asarray(y)).astype(str)
    small = k.map(k.value_counts()) < n
    k[small] = "rare_" + pd.Series(np.asarray(y))[small].astype(str)
    return k.values


# --------------------------------------------------------------------------------------------- Optuna
def tune_xgboost(X, y, A, threshold="prevalence", n_trials=30, fairness_weight=0.0, inner_splits=3, seed=SEED,
                 sample_weight_fn=None):
    """TPE search over XGBoost hyper-parameters with inner stratified CV on (X, y, A) only.
    Returns (best params, optuna study)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y, A = np.asarray(y), np.asarray(A)
    folds = list(StratifiedKFold(inner_splits, shuffle=True, random_state=seed).split(X, _key(y, A, inner_splits)))
    prepped = []
    for tr, te in folds:
        pre = make_preprocessor().fit(X.iloc[tr])
        prepped.append((pre.transform(X.iloc[tr]), pre.transform(X.iloc[te]), tr, te))

    def objective(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
             "max_depth": trial.suggest_int("max_depth", 2, 6),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
             "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10, log=True),
             "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
        pred = np.zeros(len(y), int)
        for Ztr, Zte, tr, te in prepped:
            w = sample_weight_fn(y[tr], A[tr]) if sample_weight_fn else None
            m = XGBClassifier(**(XGB_BASE | p)).fit(Ztr, y[tr], sample_weight=w)
            pred[te] = (m.predict_proba(Zte)[:, 1] >= _t(threshold, y[tr])).astype(int)
        r = fairness_report(y, pred, A)
        trial.set_user_attr("balanced_acc", r["Balanced acc."]); trial.set_user_attr("eodds", r["EOdds diff"])
        return r["Balanced acc."] - fairness_weight * r["EOdds diff"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study


# --------------------------------------------------------------------------------------------- group thresholds
def fit_group_thresholds(scores, y, A, t_global, target_tpr=None) -> tuple[dict, float]:
    """One cut-off per group: the highest threshold at which the group's sensitivity >= target (default: the
    overall sensitivity at t_global). Groups without CKD cases keep t_global."""
    s, y, A = np.asarray(scores, float), np.asarray(y), np.asarray(A)
    if target_tpr is None:
        target_tpr = float((s[y == 1] >= t_global).mean()) if (y == 1).any() else 1.0
    thr = {}
    for g in np.unique(A):
        pos = np.sort(s[(A == g) & (y == 1)])[::-1]          # descending scores of the group's CKD patients
        if len(pos) == 0:
            thr[str(g)] = float(t_global); continue
        k = max(1, int(np.ceil(target_tpr * len(pos) - 1e-9)))  # need k detected patients
        thr[str(g)] = float(pos[min(k, len(pos)) - 1])
    return thr, target_tpr


def apply_group_thresholds(scores, A, thr: dict, default: float):
    s, A = np.asarray(scores, float), np.asarray(A).astype(str)
    t = np.array([thr.get(a, default) for a in A])
    return (s >= t).astype(int)


# --------------------------------------------------------------------------------------------- evaluation
def fit_predict_ext(method, model_name, Xtr, ytr, Atr, Xte, Ate, threshold=0.5, proxy_cols=(), seed=SEED):
    """Like mitigation.fit_predict, plus the deterministic group-threshold methods."""
    if method not in NEW_METHODS:
        return fit_predict(method, model_name, Xtr, ytr, Atr, Xte, Ate, threshold=threshold, proxy_cols=proxy_cols,
                           seed=seed)
    ytr, Atr, Ate = np.asarray(ytr), np.asarray(Atr), np.asarray(Ate)
    pre = make_preprocessor().fit(Xtr)
    Ztr, Zte = pre.transform(Xtr), pre.transform(Xte)
    kw = {"sample_weight": reweighing_weights(ytr, Atr)} if method == RW_GROUP_T and model_name != "KNN" else {}
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = cross_val_predict(make_classifier(model_name), Ztr, ytr, cv=inner, method="predict_proba",
                            params=kw or None)[:, 1]
    clf = make_classifier(model_name).fit(Ztr, ytr, **kw)
    t = _t(threshold, ytr)
    thr, _ = fit_group_thresholds(oof, ytr, Atr, t)
    p = clf.predict_proba(Zte)[:, 1]
    return apply_group_thresholds(p, Ate, thr, t), p


def cross_validate_ext(X, y, A, model_name, method=BASELINE, n_splits=5, n_repeats=3, threshold=0.5,
                       proxy_cols=(), tune=None, log=None, cache=None):
    """Repeated stratified K-fold (same protocol as evaluation.cross_validate). tune: None or dict of
    tune_xgboost kwargs - then TUNED is re-tuned inside every training fold (nested, no leakage).
    cache: optional dict; tuned parameters are re-used for the same (repeat, fold, tune settings), so several
    variants that share a tuned model do not repeat the search. Tuning time is still counted for each variant.
    Returns (metrics per repeat, [(pred, proba)] per repeat, timing dict)."""
    y, A = pd.Series(np.asarray(y)), pd.Series(np.asarray(A))
    rows, preds, fit_s = [], [], []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED + rep)
        pred, proba = np.zeros(len(y), int), np.full(len(y), np.nan)
        for f, (tr, te) in enumerate(skf.split(X, _key(y, A, n_splits))):
            t0 = time.perf_counter()
            if tune is not None:
                ck = (rep, f, tuple(sorted((k, str(v)) for k, v in tune.items())))
                if cache is not None and ck in cache:
                    params, secs = cache[ck]
                    t0 -= secs
                else:
                    params, _ = tune_xgboost(X.iloc[tr], y.iloc[tr], A.iloc[tr], threshold=threshold, seed=SEED + rep,
                                             **tune)
                    if cache is not None:
                        cache[ck] = (params, time.perf_counter() - t0)
                set_tuned_params(params)
            p, pr = fit_predict_ext(method, model_name, X.iloc[tr], y.iloc[tr], A.iloc[tr], X.iloc[te], A.iloc[te],
                                    threshold=threshold, proxy_cols=proxy_cols, seed=SEED + rep)
            fit_s.append(time.perf_counter() - t0)
            pred[te] = p
            if pr is not None:
                proba[te] = pr
        rows.append(fairness_report(y, pred, A, None if np.isnan(proba).any() else proba))
        preds.append((pred, proba.copy()))
        if log:
            log(f"      repeat {rep + 1}: bal.acc {rows[-1]['Balanced acc.']:.3f} EOdds {rows[-1]['EOdds diff']:.3f}")
    return pd.DataFrame(rows), preds, {"fit+predict s / fold": float(np.mean(fit_s))}


# --------------------------------------------------------------------------------------------- deployable bundles
class ExpGradModel:
    """Exponentiated Gradient wrapper with predict_proba (probability of CKD under the randomised classifier)."""

    def __init__(self, mitigator):
        self.mitigator = mitigator

    def predict_proba(self, Z):
        return np.asarray(self.mitigator._pmf_predict(np.asarray(Z)), float)


def bundle_path(spec, feature_set, attribute, kind):
    from .diagnosis import model_path
    return MODEL_DIR / model_path(spec, feature_set, attribute).name.replace(".joblib", f"__{kind}.joblib")


def train_bundle(spec, feature_set, attribute, kind="fair", n_trials=30, save=True, log=None):
    """kind: 'unfair' | 'reweighing' | 'expgrad' | 'fair'. Bundle keys are compatible with diagnosis.predict_patient
    plus: kind, group_thresholds, background (for SHAP of non-tree models), train_seconds."""
    from fairlearn.reductions import EqualizedOdds, ErrorRate, ExponentiatedGradient
    t0 = time.perf_counter()
    X, y, A = spec.get(feature_set, attribute)
    yv, Av = y.values, A.values
    pre = make_preprocessor().fit(X)
    Z = pre.transform(X)
    t_glob = _t(spec.threshold, yv)
    gthr, info = None, {}
    if kind == "unfair":
        model = make_classifier("XGBoost").fit(Z, yv)
    elif kind == "reweighing":
        model = make_classifier("XGBoost").fit(Z, yv, sample_weight=reweighing_weights(yv, Av))
    elif kind == "expgrad":
        if spec.threshold == "prevalence":
            pos = float(yv.mean())
            obj = ErrorRate(costs={"fn": 0.5 / pos, "fp": 0.5 / (1 - pos)})
            mit = ExponentiatedGradient(make_classifier("XGBoost"), EqualizedOdds(difference_bound=0.02), objective=obj,
                                        max_iter=50)
            t_glob = 0.5
        else:
            mit = ExponentiatedGradient(make_classifier("XGBoost"), EqualizedOdds(difference_bound=0.02), max_iter=50)
        mit.fit(Z, yv, sensitive_features=Av)
        model = ExpGradModel(mit)
    elif kind == "fair":
        w = reweighing_weights(yv, Av)
        params, study = tune_xgboost(X, y, A, threshold=spec.threshold, n_trials=n_trials,
                                     sample_weight_fn=reweighing_weights)
        info = {"tuned_params": params, "inner_balanced_acc": study.best_trial.user_attrs["balanced_acc"]}
        oof = cross_val_predict(XGBClassifier(**(XGB_BASE | params)), Z, yv, method="predict_proba",
                                cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                params={"sample_weight": w})[:, 1]
        model = XGBClassifier(**(XGB_BASE | params)).fit(Z, yv, sample_weight=w)
        gthr, target = fit_group_thresholds(oof, yv, Av, t_glob)
        info["target_sensitivity"] = target
    else:
        raise ValueError(kind)
    rng = np.random.default_rng(SEED)
    b = {"dataset": spec.name, "dataset_key": spec.key, "feature_set": feature_set, "attribute": attribute,
         "kind": kind, "model_name": KINDS[kind], "features": list(X.columns), "preprocessor": pre, "model": model,
         "threshold": t_glob, "group_thresholds": gthr, "groups": sorted(map(str, np.unique(Av))),
         "labels": spec.labels, "binary": [c for c in spec.binary if c in X.columns],
         "medians": X.median().to_dict(), "mins": X.min().to_dict(), "maxs": X.max().to_dict(),
         "n_train": len(y), "prevalence": float(yv.mean()), "examples": reference_patients(X, y),
         "background": Z[rng.choice(len(Z), min(100, len(Z)), replace=False)],
         "train_seconds": round(time.perf_counter() - t0, 2), **info}
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(b, bundle_path(spec, feature_set, attribute, kind))
    if log:
        log(f"      {kind:10s} trained in {b['train_seconds']:.1f} s")
    return b


def infer_group(attribute, values: dict):
    """Sensitive group from the patient's own inputs where possible (age, sex); None otherwise."""
    age, fem = values.get("age"), values.get("female")
    ok = lambda v: v is not None and not (isinstance(v, float) and np.isnan(v))
    if attribute == "Age group" and ok(age):
        return "Elderly (>=60)" if age >= 60 else "Non-elderly (<60)"
    if attribute == "Sex" and ok(fem):
        return "Female" if fem >= 0.5 else "Male"
    if attribute == "Age × Sex" and ok(age) and ok(fem):
        return ("60+" if age >= 60 else "<60") + (" Female" if fem >= 0.5 else " Male")
    return None


def explain_ext(bundle, x: pd.DataFrame):
    """SHAP values for one or more patients, for any bundle kind (TreeExplainer for XGBoost, permutation SHAP with
    a stored training background otherwise)."""
    import shap
    from .explain import explain
    m, pre = bundle["model"], bundle["preprocessor"]
    if hasattr(m, "get_booster"):
        return explain(m, pre, x, bundle["labels"])
    Z = pre.transform(x)
    ex = shap.PermutationExplainer(lambda z: m.predict_proba(z)[:, 1], bundle["background"], seed=SEED)
    sv = ex(Z, max_evals=2 * Z.shape[1] + 1 if Z.shape[1] < 20 else 500)
    sv.data = pre.named_steps["impute"].transform(x)
    sv.feature_names = [bundle["labels"].get(c, c) for c in x.columns]
    return sv


def predict_ext(bundle, values: dict, group=None, explain=True) -> dict:
    """Probability, decision and (optionally) SHAP explanation for one patient with any bundle kind."""
    x = pd.DataFrame([{f: values.get(f, np.nan) for f in bundle["features"]}], dtype=float)
    t0 = time.perf_counter()
    p = float(bundle["model"].predict_proba(bundle["preprocessor"].transform(x))[0, 1])
    g = group or infer_group(bundle["attribute"], values)
    t = bundle["threshold"]
    if bundle.get("group_thresholds") and g is not None:
        t = bundle["group_thresholds"].get(str(g), t)
    out = {"probability": p, "ckd": bool(p >= t), "threshold": float(t), "group": g, "model": bundle["model_name"],
           "kind": bundle.get("kind", "reweighing"), "predict_ms": round(1000 * (time.perf_counter() - t0), 2)}
    if explain:
        out["shap"] = explain_ext(bundle, x)[0]
    return out


def load_bundle(spec, feature_set, attribute, kind):
    p = bundle_path(spec, feature_set, attribute, kind)
    return joblib.load(p) if p.exists() else None
