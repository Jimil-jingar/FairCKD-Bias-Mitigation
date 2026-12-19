# Run from the repository root:
#   python scripts/run_upgrade10.py --all                 (every configuration, one after another)
#   python scripts/run_upgrade10.py --config 3            (one configuration; 0-7, see --list)
"""upgrade-10 evaluation + analysis (ablation, group AUC, McNemar, confusion, error analysis, timing,
NHANES 2021-23 external test). Results: results/upgrade10/<experiment>/."""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

from fairckd.data import load
from fairckd.nhanes2021 import load_nhanes_2021
from fairckd.upgrade_eval import OUT, run_upgrade
from scripts.train_upgrade_models import CONFIGS


def summary():
    rows = []
    for d in sorted(OUT.glob("*/tables/ablation.csv")):
        a = pd.read_csv(d).set_index("Variant")
        row = {"Experiment": d.parent.parent.name}
        for v in ["Unfair baseline (XGBoost)", "FairCKD (full)"]:
            row[f"{v}: bal.acc"] = a.loc[v, "Balanced acc."]; row[f"{v}: EOdds"] = a.loc[v, "EOdds diff"]
        ext = d.parent / "external.csv"
        if ext.exists():
            e = pd.read_csv(ext).set_index("Model")
            row["2021-23 FairCKD bal.acc"] = e.iloc[-1]["Balanced acc."]; row["2021-23 FairCKD EOdds"] = e.iloc[-1]["EOdds diff"]
        rows.append(row)
    s = pd.DataFrame(rows).round(3)
    s.to_csv(OUT / "SUMMARY.csv", index=False)
    return s


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true"); ap.add_argument("--config", type=int)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args()
    if a.list:
        for i, c in enumerate(CONFIGS):
            print(i, *c)
        raise SystemExit
    if a.summary:
        print(summary().to_string()); raise SystemExit
    todo = range(len(CONFIGS)) if a.all else [a.config]
    for i in todo:
        key, fs, at = CONFIGS[i]
        spec = load(key)
        ext = load_nhanes_2021() if key == "nhanes" else None
        print(f"[{i}] {spec.name} | {fs} | {at}", flush=True)
        run_upgrade(spec, fs, at, repeats=a.repeats, n_trials=a.trials, external=ext,
                    log=lambda m: print(m, flush=True))
    summary()
