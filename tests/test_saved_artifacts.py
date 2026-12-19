"""upgrade-10: checks that the files shipped with the project actually work on this machine
(saved models load and predict, saved results load, every app page renders)."""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = sorted((ROOT / "models").glob("*.joblib"))
RESULTS = sorted((ROOT / "results").glob("*/results.joblib"))


@pytest.mark.parametrize("path", MODELS, ids=[p.stem for p in MODELS])
def test_saved_model_loads_and_predicts(path):
    from fairckd.diagnosis import predict_patient
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = joblib.load(path)
    p_h, _, _ = predict_patient(b, b["examples"]["healthy"])
    p_c, _, _ = predict_patient(b, b["examples"]["ckd"])
    assert 0 <= p_h <= 1 and 0 <= p_c <= 1 and p_h < p_c


@pytest.mark.parametrize("path", RESULTS, ids=[p.parent.name for p in RESULTS])
def test_saved_results_load(path):
    R = joblib.load(path)
    assert {"baseline_raw", "mitigation_raw", "select"} <= set(R)


PAGES = sorted((ROOT / "app" / "views").glob("*.py"))


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_app_page_renders(page):
    """Render each Streamlit page headless with the default sidebar choices; no exception may be raised."""
    from streamlit.testing.v1 import AppTest
    sys.path.insert(0, str(ROOT / "app"))
    at = AppTest.from_file(str(page), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
