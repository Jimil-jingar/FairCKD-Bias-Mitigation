"""upgrade-10: NHANES 2021-23 external cohort."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairckd import nhanes2021 as N
from fairckd.data import load_nhanes

pytestmark = pytest.mark.skipif(not N.CSV.exists(), reason="data/nhanes_ckd_2021.csv not built")


@pytest.fixture(scope="module")
def spec():
    return N.load_nhanes_2021()


def test_same_features_and_attributes_as_development_cohort(spec):
    dev = load_nhanes()
    assert spec.feature_sets == dev.feature_sets and list(spec.sensitive) == list(dev.sensitive)
    for fs in spec.feature_sets.values():          # label inputs are never model features
        assert not {"creatinine", "acr", "acr_unbridged", "egfr_2021", "ckd", "ckd_unbridged"} & set(fs)


def test_cohort_size_and_prevalence_plausible(spec):
    X, y, A = spec.get(list(spec.feature_sets)[0], "Race/ethnicity")
    assert 5000 < len(y) < 6500 and 0.12 < y.mean() < 0.25
    assert (spec.df.age >= 18).all()


def test_kdigo_label(spec):
    d = spec.df
    assert ((d.ckd == 1) == ((d.egfr_2021 < 60) | (d.acr >= 30))).all()


def test_albumin_bridge_equations_are_inverse_of_forward():
    a, b = N.ALBUMIN_BRIDGE                     # old = a + b * new ; CDC forward: new = 1.381 + 0.8407 * old
    old = np.array([5.0, 30.0, 300.0])
    assert np.allclose(a + b * (1.381 + 0.8407 * old), old, rtol=0.01, atol=0.1)


def test_unbridged_label_differs_only_slightly(spec):
    flips = (spec.df.ckd != spec.df.ckd_unbridged).mean()
    assert 0 < flips < 0.03
