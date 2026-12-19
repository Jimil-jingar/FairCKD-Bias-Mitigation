"""NHANES August 2021 - August 2023 (cycle "L") as a second, newer external test cohort.

Same analysis table as `data.build_nhanes` (adults >= 18 with serum creatinine and urine ACR, KDIGO CKD label
eGFR < 60 [race-free CKD-EPI 2021] or ACR >= 30 mg/g), with three documented differences of this cycle:

1. Blood pressure: NHANES stopped auscultatory (mercury) BP after 2017-18. Only oscillometric readings
   (BPXO_L: BPXOSY1-3 / BPXODI1-3, Omron HEM-907XL) exist; they are averaged the same way.
2. Urine albumin: the assay changed from fluorescent immunoassay to LC-MS/MS (new values ~6 % higher).
   CDC's backward bridging equation (ALB_CR_L documentation) makes 2021-23 values comparable with earlier
   cycles:  URXUMA_old = -1.643 + 1.189 * URXUMA_new   (mg/L).   ACR = albumin (mg/L) / urine creatinine (mg/dL) * 100.
   No adjustment is recommended for urine creatinine.
3. Biochemistry analyser: Cobas 6000 -> Cobas 8000. CDC's backward Deming equations (BIOPRO_L documentation)
   are applied to the inputs whose bridging study showed a significant difference (glucose, BUN, sodium,
   potassium). No adjustment is recommended for serum creatinine, albumin or uric acid, so the eGFR part of the
   label needs no change.
`bridge=False` keeps the raw 2021-23 values (sensitivity analysis); both labels are stored (ckd, ckd_unbridged).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import (AGE_CUTOFF, DATA_DIR, HIGHER_INCOME, LOW_INCOME, NHANES_LABELS, NHANES_RACE, NHANES_ROUTINE,
                   NHANES_SCREENING, PIR_CUTOFF, DatasetSpec, _age_group, egfr_ckdepi_2009, egfr_ckdepi_2021)

FOLDER = DATA_DIR / "nhanes_2021"
CSV = DATA_DIR / "nhanes_ckd_2021.csv"
FILES = ["DEMO_L", "BIOPRO_L", "ALB_CR_L", "CBC_L", "BPXO_L", "BMX_L", "DIQ_L"]

# CDC backward bridging equations: value comparable with earlier cycles = a + b * value measured in 2021-23
ALBUMIN_BRIDGE = (-1.643, 1.189)
BIOPRO_BRIDGE = {"glucose": (-0.7821, 0.9669), "bun": (0.09386, 1.021),
                 "sodium": (41.95, 0.6983), "potassium": (0.2108, 0.923)}


def build_nhanes_2021(folder=FOLDER, bridge=True) -> pd.DataFrame:
    folder = Path(folder)

    def read(n):
        p = folder / f"{n}.xpt"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run:  python scripts/download_nhanes_2021.py")
        return pd.read_sas(p, format="xport")

    d = read("DEMO_L")[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "WTMEC2YR", "INDFMPIR"]]
    for n in FILES[1:]:
        d = d.merge(read(n), on="SEQN", how="left")
    o = pd.DataFrame({"SEQN": d.SEQN.astype(int), "age": d.RIDAGEYR, "female": (d.RIAGENDR == 2).astype(int)})
    o["sex"] = np.where(o.female == 1, "Female", "Male")
    o["weight"] = d.WTMEC2YR
    o["race"] = d.RIDRETH3.map(NHANES_RACE)
    o["pir"] = d.INDFMPIR
    sy = [f"BPXOSY{i}" for i in (1, 2, 3)]; di = [f"BPXODI{i}" for i in (1, 2, 3)]
    o["sbp"] = d[sy].where(d[sy] >= 40).mean(axis=1)
    o["dbp"] = d[di].where(d[di] >= 20).mean(axis=1)
    o["htn"] = ((o.sbp >= 140) | (o.dbp >= 90)).astype(float).where(o.sbp.notna())
    o["dm"] = d.DIQ010.map({1: 1, 2: 0, 3: 0})
    o["bmi"] = d.BMXBMI
    for new, old in [("glucose", "LBXSGL"), ("bun", "LBXSBU"), ("albumin_serum", "LBXSAL"),
                     ("uric_acid", "LBXSUA"), ("sodium", "LBXSNASI"), ("potassium", "LBXSKSI"),
                     ("hemo", "LBXHGB"), ("wbc", "LBXWBCSI"), ("rbc", "LBXRBCSI"), ("hct", "LBXHCT"),
                     ("creatinine", "LBXSCR")]:
        o[new] = d[old]
    if bridge:
        for c, (a, b) in BIOPRO_BRIDGE.items():
            o[c] = a + b * o[c]
    alb_new, ucr = d.URXUMA, d.URXUCR
    alb_old = (ALBUMIN_BRIDGE[0] + ALBUMIN_BRIDGE[1] * alb_new).clip(lower=0)
    o["acr_unbridged"] = alb_new / ucr * 100
    o["acr"] = (alb_old if bridge else alb_new) / ucr * 100
    o = o[(o.age >= 18) & o.creatinine.notna() & o.acr.notna() & np.isfinite(o.acr)].copy()
    fem, blk = o.female.values == 1, (o.race == "Non-Hispanic Black").values
    o["egfr_2021"] = egfr_ckdepi_2021(o.creatinine.values, o.age.values, fem)
    o["egfr_2009"] = egfr_ckdepi_2009(o.creatinine.values, o.age.values, fem, blk)
    o["ckd"] = ((o.egfr_2021 < 60) | (o.acr >= 30)).astype(int)
    o["ckd_unbridged"] = ((o.egfr_2021 < 60) | (o.acr_unbridged >= 30)).astype(int)
    o["ckd_2009"] = ((o.egfr_2009 < 60) | (o.acr >= 30)).astype(int)
    o["age_group"] = _age_group(o.age)
    o["age_short"] = np.where(o.age >= AGE_CUTOFF, "60+", "<60")
    o["age_sex"] = o.age_short + " " + o.sex
    o["age_race"] = o.age_short + " " + o.race
    o["income_group"] = np.where(o.pir.isna(), None, np.where(o.pir < PIR_CUTOFF, LOW_INCOME, HIGHER_INCOME))
    return o.reset_index(drop=True)


def load_nhanes_2021(csv=CSV, folder=FOLDER, rebuild=False) -> DatasetSpec:
    csv = Path(csv)
    if rebuild or not csv.exists():
        build_nhanes_2021(folder).to_csv(csv, index=False)
    df = pd.read_csv(csv)
    return DatasetSpec(
        key="nhanes2021", name="NHANES 2021-2023 (external)",
        description=f"{len(df):,} US adults (Aug 2021 - Aug 2023). Same KDIGO label as 2017-18; urine albumin and "
                    "four biochemistry inputs bridged to the earlier assays with CDC equations; oscillometric BP.",
        df=df,
        feature_sets={"Routine blood tests (17 features, no kidney-function tests)": NHANES_ROUTINE,
                      "Primary-care screening (8 features)": NHANES_SCREENING},
        sensitive={"Sex": "sex", "Race/ethnicity": "race", "Age group": "age_group",
                   "Age × Sex": "age_sex", "Age × Race": "age_race", "Income group": "income_group"},
        proxy_cols={"Sex": ["female"], "Race/ethnicity": [], "Age group": ["age"],
                    "Age × Sex": ["age", "female"], "Age × Race": ["age"], "Income group": []},
        labels=NHANES_LABELS, binary=["female", "htn", "dm"], threshold="prevalence",
    )


def cohort_comparison(*specs) -> pd.DataFrame:
    """Adults, CKD prevalence and the two label components per cohort (for the thesis table)."""
    rows = []
    for s in specs:
        df = s.df
        rows.append({"Cohort": s.name, "Adults": len(df), "CKD (%)": 100 * df.ckd.mean(),
                     "eGFR < 60 (%)": 100 * (df.egfr_2021 < 60).mean(), "ACR >= 30 mg/g (%)": 100 * (df.acr >= 30).mean(),
                     "Female (%)": 100 * df.female.mean(), "Age >= 60 (%)": 100 * (df.age >= 60).mean()})
    return pd.DataFrame(rows).round(2)
