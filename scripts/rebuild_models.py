# Run from the repository root:  python scripts/rebuild_models.py
"""Re-create the saved decision-support models in models/ with the installed library versions.

Pickled XGBoost models are tied to the XGBoost build that wrote them; the copies shipped with the project
could not be read on this machine ("input stream corrupted"). This retrains every bundle with the unchanged
`fairckd.diagnosis.train_final_model` (XGBoost + Reweighing, seed 42), so the content is the same model,
just serialised by the current versions. Then it checks that each file loads and predicts."""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib

from fairckd.data import load
from fairckd.diagnosis import model_path, predict_patient, train_final_model

warnings.simplefilter("ignore")
CONFIGS = [("uci", "Full clinical panel (24 features)", "Age group"),
           ("uci", "Primary-care screening (10 features, no kidney labs)", "Age group")] + \
          [("nhanes", "Routine blood tests (17 features, no kidney-function tests)", a)
           for a in ["Sex", "Race/ethnicity", "Age group", "Age × Sex", "Age × Race", "Income group"]]

if __name__ == "__main__":
    specs = {}
    for key, fs, at in CONFIGS:
        spec = specs.setdefault(key, load(key))
        train_final_model(spec, fs, at, save=True)
        b = joblib.load(model_path(spec, fs, at))
        p_h = predict_patient(b, b["examples"]["healthy"])[0]
        p_c = predict_patient(b, b["examples"]["ckd"])[0]
        print(f"{model_path(spec, fs, at).name:55s} healthy {p_h:.3f}  ckd {p_c:.3f}")
