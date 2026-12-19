# Run from the repository root:  python scripts/check_models.py
"""Check that every saved model loads and predicts on this laptop. Retrains (same code, same data) any that do not,
e.g. after a library-version change. Exit code 0 = all models OK."""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")


def works(path):
    try:
        b = joblib.load(path)
        x = pd.DataFrame([b["medians"]])[b["features"]].astype(float)
        p = b["model"].predict_proba(b["preprocessor"].transform(x))[:, 1]
        return bool(np.isfinite(p).all())
    except Exception as e:  # noqa: BLE001
        print(f"  BROKEN {path.relative_to(ROOT)}: {type(e).__name__}: {str(e)[:80]}")
        return False


if __name__ == "__main__":
    old = sorted((ROOT / "models").glob("*.joblib"))
    new = sorted((ROOT / "models" / "upgrade10").glob("*.joblib"))
    bad_old = [p for p in old if not works(p)]
    bad_new = [p for p in new if not works(p)]
    print(f"models: {len(old) - len(bad_old)}/{len(old)} OK, upgrade10: {len(new) - len(bad_new)}/{len(new)} OK")
    if bad_old:
        print("Retraining the original models (about 1 minute)...", flush=True)
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "rebuild_models.py")], check=True, cwd=ROOT)
    if bad_new:
        print(f"Retraining {len(bad_new)} upgrade-10 models (a few minutes)...", flush=True)
        from fairckd import proposed as P
        from fairckd.data import load
        specs = {}
        for p in bad_new:
            for key in ("uci", "nhanes"):
                spec = specs.setdefault(key, load(key))
                for fs in spec.feature_sets:
                    for at in spec.sensitive:
                        for kind in P.KINDS:
                            if P.bundle_path(spec, fs, at, kind) == p:
                                print("  retrain", p.name, flush=True)
                                P.train_bundle(spec, fs, at, kind, n_trials=30)
    still = [p for p in old + new if not works(p)]
    print("ALL MODELS OK" if not still else f"{len(still)} models still broken")
    sys.exit(1 if still else 0)
