"""upgrade-10: FastAPI endpoints + prediction database (temporary SQLite file)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["DATABASE_URL"] = f"sqlite:///{(tmp_path_factory.mktemp('db') / 'test.db').as_posix()}"
    from fastapi.testclient import TestClient
    import api.main as M
    yield TestClient(M.app)
    os.environ.pop("DATABASE_URL")


UCI = {"dataset": "uci", "feature_set": "full", "attribute": "Age group"}
SICK = {"age": 62, "bp": 90, "sg": 1.010, "al": 3, "su": 1, "rbc": 1, "pc": 1, "pcc": 1, "ba": 0, "bgr": 210,
        "bu": 90, "sc": 5.2, "sod": 131, "pot": 5.1, "hemo": 8.9, "pcv": 28, "wc": 11000, "rc": 3.2,
        "htn": 1, "dm": 1, "cad": 0, "appet": 1, "pe": 1, "ane": 1}


def test_health_and_configs(client):
    r = client.get("/health"); assert r.status_code == 200 and r.json()["status"] == "ok"
    c = client.get("/configs").json()
    assert {x["dataset"] for x in c} == {"uci", "nhanes"} and all(x["features"] for x in c)


def test_predict_saves_to_database(client):
    r = client.post("/predict", json={**UCI, "values": SICK, "patient_id": "T-1"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["ckd"] is True and j["group"] == "Elderly (>=60)" and j["prediction_id"] >= 1
    rows = client.get("/predictions").json()
    assert rows[0]["patient_id"] == "T-1" and rows[0]["model_kind"] == "fair"


def test_missing_values_are_imputed(client):
    j = client.post("/predict", json={**UCI, "values": {"age": 40, "sc": None}, "save": False}).json()
    assert "sc" in j["imputed"] and 0 <= j["probability"] <= 1 and "prediction_id" not in j


def test_explain_returns_factors(client):
    j = client.post("/explain", json={**UCI, "values": SICK, "model": "unfair", "save": False}).json()
    assert j["kind"] == "unfair" and len(j["top_factors"]) >= 5 and "average_risk" in j


def test_compare_unfair_vs_fair(client):
    j = client.post("/compare", json={**UCI, "values": SICK, "save": False}).json()
    assert set(j) == {"unfair", "fair"} and j["fair"]["kind"] == "fair"


def test_validation_errors(client):
    assert client.post("/predict", json={**UCI, "values": {"nonsense": 1}}).status_code == 422
    assert client.post("/predict", json={**UCI, "attribute": "Height", "values": {}}).status_code == 404
    assert client.post("/predict", json={**UCI, "values": {}, "group": "Martians"}).status_code == 422


def test_pwa_served(client):
    r = client.get("/app/")
    assert r.status_code == 200 and "manifest" in r.text
    assert client.get("/app/manifest.webmanifest").status_code == 200
    assert client.get("/app/sw.js").status_code == 200
