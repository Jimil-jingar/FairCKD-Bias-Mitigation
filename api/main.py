"""FairCKD REST API (FastAPI).

Start:   python -m uvicorn api.main:app --port 8000        (docs: http://localhost:8000/docs, PWA: http://localhost:8000/app/)

Endpoints
  GET  /health                      status, database, number of models
  GET  /configs                     available dataset / feature set / attribute configurations and their inputs
  POST /predict                     CKD risk for one patient (fair model by default, or unfair / reweighing / expgrad);
                                    every prediction is stored in the database
  POST /compare                     the same patient through the unfair and the fair model, side by side
  POST /explain                     SHAP contributions (percentage points of risk) for one patient
  GET  /fairness                    validated fairness metrics of each model (cross-validation + NHANES 2021-23)
  GET  /predictions                 latest stored predictions
"""
from __future__ import annotations

import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from api.db import Prediction, make_engine, session_factory
from fairckd import proposed as P
from fairckd.data import load
from fairckd.explain import probability_contributions
from fairckd.pipeline import slug

Kind = Literal["fair", "unfair", "reweighing", "expgrad"]
DATASETS = {"uci": "UCI Chronic Kidney Disease", "nhanes": "NHANES 2017-2018"}

app = FastAPI(title="FairCKD API", version="2.0.0-upgrade10",
              description="Fairness-aware chronic kidney disease screening. Research prototype, not a medical device.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
ENGINE = make_engine()
SessionLocal = session_factory(ENGINE)


@lru_cache(maxsize=4)
def spec_for(key):
    if key not in DATASETS:
        raise HTTPException(404, f"dataset must be one of {list(DATASETS)}")
    return load(key)


def resolve(dataset, feature_set, attribute):
    spec = spec_for(dataset)
    fs = next((f for f in spec.feature_sets if not feature_set or feature_set.lower() in f.lower()), None)
    if fs is None:
        raise HTTPException(404, f"feature_set not found; options: {list(spec.feature_sets)}")
    if attribute not in spec.sensitive:
        raise HTTPException(404, f"attribute not found; options: {list(spec.sensitive)}")
    return spec, fs, attribute


@lru_cache(maxsize=64)
def bundle(dataset, fs, attribute, kind):
    spec = spec_for(dataset)
    b = P.load_bundle(spec, fs, attribute, kind)
    if b is None:                       # first use: train and save (a few seconds; tuning for 'fair' up to a minute)
        b = P.train_bundle(spec, fs, attribute, kind, n_trials=15)
    return b


class PatientIn(BaseModel):
    dataset: Literal["uci", "nhanes"] = "nhanes"
    feature_set: str = Field("routine", description="part of the feature-set name, e.g. 'routine', 'full', 'screening'")
    attribute: str = Field("Race/ethnicity", description="sensitive attribute the model is made fair for")
    values: dict[str, float | None] = Field(..., description="feature -> value; missing / null = imputed",
                                            examples=[{"age": 67, "female": 1, "sbp": 150, "dbp": 85, "htn": 1, "dm": 1,
                                                       "bmi": 31, "glucose": 160, "bun": 28}])
    group: str | None = Field(None, description="patient's group for the attribute (inferred from age/sex if omitted)")
    patient_id: str | None = None
    model: Kind = "fair"
    save: bool = True


def _values(b, v):
    unknown = sorted(set(v) - set(b["features"]))
    if unknown:
        raise HTTPException(422, f"unknown features {unknown}; expected some of {b['features']}")
    return {f: (np.nan if v.get(f) is None else float(v[f])) for f in b["features"]}


def _factors(sv, top=8):
    t, p0, p1 = probability_contributions(sv, top=top)
    t = t.replace({np.nan: None})
    return [{"feature": r.Feature, "value": r.Value, "contribution_pp": round(float(r["Contribution (pp)"]), 2)}
            for _, r in t.iterrows()], p0, p1


def _predict(p: PatientIn, kind: str, explain=True):
    spec, fs, at = resolve(p.dataset, p.feature_set, p.attribute)
    b = bundle(p.dataset, fs, at, kind)
    vals = _values(b, p.values)
    if p.group is not None and p.group not in b["groups"]:
        raise HTTPException(422, f"group must be one of {b['groups']}")
    o = P.predict_ext(b, vals, group=p.group, explain=explain)
    out = {"model": o["model"], "kind": kind, "probability": round(o["probability"], 4), "ckd": o["ckd"],
           "decision": "CKD likely - confirm with eGFR and urine ACR" if o["ckd"] else "CKD unlikely",
           "threshold": round(o["threshold"], 4), "group": o["group"], "latency_ms": o["predict_ms"],
           "imputed": [f for f, v in vals.items() if np.isnan(v)]}
    if explain:
        out["top_factors"], p0, _ = _factors(o["shap"])
        out["average_risk"] = round(p0, 4)
    if p.save:
        with SessionLocal() as s:
            row = Prediction(patient_id=p.patient_id, dataset=p.dataset, feature_set=fs, attribute=at,
                             patient_group=o["group"], model_kind=kind, model_name=o["model"],
                             probability=o["probability"], threshold=o["threshold"], ckd=o["ckd"],
                             latency_ms=o["predict_ms"], inputs={k: (None if np.isnan(v) else v) for k, v in vals.items()},
                             top_factors=out.get("top_factors"))
            s.add(row); s.commit(); out["prediction_id"] = row.id
    return out


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app/")


@app.get("/health")
def health():
    with SessionLocal() as s:
        n = s.query(Prediction).count()
    return {"status": "ok", "database": ENGINE.dialect.name, "stored_predictions": n,
            "saved_models": len(list(P.MODEL_DIR.glob("*.joblib")))}


@app.get("/configs")
def configs():
    out = []
    for key in DATASETS:
        spec = spec_for(key)
        for fs, cols in spec.feature_sets.items():
            X = spec.df[cols]
            out.append({"dataset": key, "feature_set": fs, "attributes": list(spec.sensitive),
                        "features": [{"name": c, "label": spec.label(c), "binary": c in spec.binary,
                                      "min": float(X[c].min()), "max": float(X[c].max()),
                                      "median": float(X[c].median())} for c in cols]})
    return out


@app.post("/predict")
def predict(p: PatientIn):
    return _predict(p, p.model, explain=False)


@app.post("/explain")
def explain(p: PatientIn):
    return _predict(p, p.model, explain=True)


@app.post("/compare")
def compare(p: PatientIn):
    """Same patient, unfair vs fair model."""
    return {"unfair": _predict(p, "unfair"), "fair": _predict(p, "fair")}


@app.get("/fairness")
def fairness(dataset: Literal["uci", "nhanes"] = "nhanes", feature_set: str = "routine",
             attribute: str = "Race/ethnicity"):
    spec, fs, at = resolve(dataset, feature_set, attribute)
    d = ROOT / "results" / "upgrade10" / slug(spec, fs, at) / "tables"
    if not (d / "ablation.csv").exists():
        raise HTTPException(404, "no evaluation results yet - run: python scripts/run_upgrade10.py --all")
    clean = lambda df: df.replace({np.nan: None}).to_dict(orient="records")
    out = {"dataset": spec.name, "feature_set": fs, "attribute": at,
           "cross_validation": clean(pd.read_csv(d / "ablation.csv")),
           "group_auc": clean(pd.read_csv(d / "group_auc.csv")),
           "mcnemar": clean(pd.read_csv(d / "mcnemar.csv"))}
    if (d / "external.csv").exists():
        out["external_nhanes_2021_23"] = clean(pd.read_csv(d / "external.csv"))
    return out


@app.get("/predictions")
def predictions(limit: int = Query(20, ge=1, le=500)):
    with SessionLocal() as s:
        rows = s.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(limit)).all()
    return [{"id": r.id, "created_at": r.created_at.isoformat(), "patient_id": r.patient_id, "dataset": r.dataset,
             "attribute": r.attribute, "group": r.patient_group, "model_kind": r.model_kind,
             "probability": r.probability, "ckd": r.ckd} for r in rows]


PWA = ROOT / "pwa"
if PWA.exists():
    app.mount("/app", StaticFiles(directory=PWA, html=True), name="pwa")

SITE = ROOT / "docs"
if (SITE / "index.html").exists():   # project website (offline copy), e.g. for VS Code's Simple Browser
    app.mount("/website", StaticFiles(directory=SITE, html=True), name="website")
