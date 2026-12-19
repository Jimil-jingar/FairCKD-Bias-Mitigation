# Run from the repository root:  python scripts/train_upgrade_models.py [--trials 30]
"""Train and save the four deployable model kinds (unfair, reweighing, expgrad, fair) for every configuration
into models/upgrade10/. Used by the API and the fair-vs-unfair app page."""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fairckd import proposed as P
from fairckd.data import load

CONFIGS = [("uci", "Full clinical panel (24 features)", "Age group"),
           ("uci", "Primary-care screening (10 features, no kidney labs)", "Age group")] + \
          [("nhanes", "Routine blood tests (17 features, no kidney-function tests)", a)
           for a in ["Sex", "Race/ethnicity", "Age group", "Age × Sex", "Age × Race", "Income group"]]

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    specs = {}
    for key, fs, at in CONFIGS:
        spec = specs.setdefault(key, load(key))
        print(f"{spec.name} | {fs} | {at}", flush=True)
        for kind in P.KINDS:
            P.train_bundle(spec, fs, at, kind, n_trials=a.trials, log=lambda m: print(m, flush=True))
