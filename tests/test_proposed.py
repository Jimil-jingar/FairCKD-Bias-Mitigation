"""upgrade-10: stacking, Optuna tuning, deterministic group thresholds, deployable bundles."""
import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairckd import data as D
from fairckd import proposed as P
from fairckd.fairness import fairness_report


@pytest.fixture(scope="module")
def uci():
    spec = D.load_uci()
    fs = "Primary-care screening (10 features, no kidney labs)"
    X, y, A = spec.get(fs, "Age group")
    idx = np.random.default_rng(0).permutation(len(y))
    return spec, fs, X, y, A, idx[:290], idx[290:]


def test_group_thresholds_equalise_sensitivity():
    rng = np.random.default_rng(0)
    A = rng.choice(["a", "b"], 4000)
    y = rng.integers(0, 2, 4000)
    s = rng.random(4000) * 0.5 + 0.5 * y * np.where(A == "a", 1.0, 0.5)    # group b's CKD patients score lower
    thr, target = P.fit_group_thresholds(s, y, A, 0.5)
    pred = P.apply_group_thresholds(s, A, thr, 0.5)
    tpr = {g: pred[(A == g) & (y == 1)].mean() for g in "ab"}
    assert thr["b"] < thr["a"]
    assert abs(tpr["a"] - tpr["b"]) < 0.01 and min(tpr.values()) >= target - 1e-9
    single = fairness_report(y, (s >= 0.5).astype(int), A)["EOpp diff"]
    assert fairness_report(y, pred, A)["EOpp diff"] < single


def test_group_thresholds_are_deterministic(uci):
    spec, fs, X, y, A, tr, te = uci
    a = P.fit_predict_ext(P.RW_GROUP_T, "XGBoost", X.iloc[tr], y.iloc[tr], A.iloc[tr], X.iloc[te], A.iloc[te])[0]
    b = P.fit_predict_ext(P.RW_GROUP_T, "XGBoost", X.iloc[tr], y.iloc[tr], A.iloc[tr], X.iloc[te], A.iloc[te])[0]
    assert (a == b).all() and (a == y.iloc[te].values).mean() > 0.75


def test_stacking_works_with_existing_mitigation(uci):
    from fairckd.mitigation import REWEIGH
    spec, fs, X, y, A, tr, te = uci
    p, pr = P.fit_predict_ext(REWEIGH, P.STACK, X.iloc[tr], y.iloc[tr], A.iloc[tr], X.iloc[te], A.iloc[te])
    assert (p == y.iloc[te].values).mean() > 0.75 and np.all((pr >= 0) & (pr <= 1))


def test_optuna_tuning_returns_params(uci):
    spec, fs, X, y, A, tr, te = uci
    params, study = P.tune_xgboost(X, y, A, threshold=0.5, n_trials=4)
    assert 2 <= params["max_depth"] <= 6 and len(study.trials) == 4
    assert 0.5 < study.best_trial.user_attrs["balanced_acc"] <= 1


def test_cross_validate_ext_nested_tuning(uci):
    spec, fs, X, y, A, tr, te = uci
    res, preds, timing = P.cross_validate_ext(X, y, A, P.TUNED, P.RW_GROUP_T, n_repeats=1, threshold=0.5,
                                              tune={"n_trials": 2})
    assert len(res) == 1 and res["Balanced acc."].iloc[0] > 0.7 and timing["fit+predict s / fold"] > 0


@pytest.mark.parametrize("kind", list(P.KINDS))
def test_bundles_predict_explain_and_pickle(kind, uci):
    spec, fs, X, y, A, tr, te = uci
    b = P.train_bundle(spec, fs, "Age group", kind, n_trials=3, save=False)
    buf = io.BytesIO(); joblib.dump(b, buf); buf.seek(0); b = joblib.load(buf)
    o = P.predict_ext(b, b["examples"]["ckd"])
    assert 0 <= o["probability"] <= 1 and o["group"] in b["groups"]
    assert len(o["shap"].values) == X.shape[1]
    if kind == "fair":
        assert set(b["group_thresholds"]) == set(b["groups"])


def test_infer_group():
    assert P.infer_group("Age group", {"age": 70}) == "Elderly (>=60)"
    assert P.infer_group("Age × Sex", {"age": 30, "female": 1.0}) == "<60 Female"
    assert P.infer_group("Race/ethnicity", {"age": 30}) is None
