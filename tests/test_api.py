import math

import pytest
from fastapi.testclient import TestClient

from backend.app import app, model

client = TestClient(app)


def test_health_reports_reasonable_accuracy():
    r = client.get("/api/health").json()
    assert r["status"] == "ok"
    assert r["train_accuracy"] > 0.9


def test_features_have_ranges():
    feats = client.get("/api/features").json()
    assert len(feats) == 6
    for f in feats:
        assert f["min"] <= f["mean"] <= f["max"]


def test_contributions_add_up_to_log_odds():
    values = [f["mean"] * 1.3 for f in client.get("/api/features").json()]
    r = client.post("/api/predict", json={"values": values}).json()
    assert r["base_value"] + sum(r["contributions"].values()) == pytest.approx(r["log_odds"])
    assert r["probability"] == pytest.approx(1 / (1 + math.exp(-r["log_odds"])))


def test_prediction_matches_sklearn():
    import numpy as np
    values = [f["max"] for f in model.feature_info()]
    r = client.post("/api/predict", json={"values": values}).json()
    z = (np.array(values) - model.mean) / model.std
    assert r["probability"] == pytest.approx(model.clf.predict_proba(z[None])[0, 1])


def test_large_tumour_is_malignant():
    values = [f["max"] for f in model.feature_info()]
    r = client.post("/api/predict", json={"values": values}).json()
    assert r["label"] == "malignant"


def test_wrong_length_is_rejected():
    assert client.post("/api/predict", json={"values": [1, 2]}).status_code == 422


def test_frontend_is_served():
    page = client.get("/")
    assert page.status_code == 200 and "Açıklamalı Tahmin Paneli" in page.text
    assert client.get("/static/app.js").status_code == 200
