"""upgrade-10: evaluation statistics with known answers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairckd import stats as S


def test_confusion_by_group_counts():
    y = np.array([1, 1, 0, 0, 1, 0]); p = np.array([1, 0, 0, 1, 1, 0]); A = np.array(list("aaaabb"))
    cm = S.confusion_by_group(y, p, A).set_index("Group")
    assert cm.loc["a", ["TP", "FN", "FP", "TN"]].tolist() == [1, 1, 1, 1]
    assert cm.loc["b", ["TP", "FN", "FP", "TN"]].tolist() == [1, 0, 0, 1]
    assert cm.loc["All", "Patients"] == 6 and cm.loc["a", "Sensitivity"] == 0.5


def test_group_auc_perfect_and_random():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000); A = rng.choice(["a", "b"], 2000)
    s = np.where(A == "a", y + 0.01 * rng.random(2000), rng.random(2000))     # group a perfect, b random
    t = S.group_auc(y, s, A, n_boot=200).set_index("Group")
    assert t.loc["a", "AUC"] == pytest.approx(1.0) and 0.44 < t.loc["b", "AUC"] < 0.56
    assert t.loc["b", "95% CI low"] < t.loc["b", "AUC"] < t.loc["b", "95% CI high"]


def test_mcnemar_known_values():
    # 10 discordant pairs, all in favour of A  -> exact p = 2 * 0.5**10
    y = np.ones(30, int); a = np.ones(30, int); b = np.r_[np.zeros(10, int), np.ones(20, int)]
    r = S.mcnemar(y, a, b)
    assert r["A right, B wrong (b)"] == 10 and r["A wrong, B right (c)"] == 0
    assert r["p (exact)"] == pytest.approx(2 * 0.5 ** 10)
    assert r["Chi2 (cont. corr.)"] == pytest.approx(8.1)
    assert S.mcnemar(y, a, a)["p (exact)"] == 1.0


def test_error_analysis_shares():
    y = np.array([1, 1, 1, 1, 0, 0]); p = np.array([0, 0, 1, 1, 0, 0]); A = np.array(list("aabbab"))
    e = S.error_analysis(y, p, A).set_index("Group")
    assert e.loc["a", "Share of missed cases (%)"] == 100 and e.loc["a", "Over-represented in misses"] == 50


def test_missed_profile_finds_feature():
    rng = np.random.default_rng(1)
    n = 400
    X = pd.DataFrame({"f": rng.normal(size=n), "g": rng.normal(size=n)})
    y = np.ones(n, int); A = np.array(["a"] * n)
    p = (X.f > 0).astype(int).values                                       # missed patients have low f
    mp = S.missed_profile(X, y, p, A, top=1)
    assert mp.Feature.iloc[0] == "f" and mp.SMD.iloc[0] < -1
