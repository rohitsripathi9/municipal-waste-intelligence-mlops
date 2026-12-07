from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from predict import run_predict
from src.api import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["frozen"] is True


def test_valid_prediction():
    payload = {
        "record_id": "TEST_001",
        "households_served": 1400,
        "commercial_units": 120,
        "days_since_collection": 2.5,
        "previous_fill_level": 50.0,
        "footfall_index": 60.0,
        "recycling_participation": 40.0,
        "rainfall": 12.0,
        "public_event": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["record_id"] == "TEST_001"
    assert body["predicted_collection_volume_m3"] >= 0.0
    assert body["unit"] == "cubic_metres"


def test_invalid_negative_households():
    payload = {
        "record_id": "TEST_NEG",
        "households_served": -10,
        "commercial_units": 50,
        "days_since_collection": 2.0,
        "previous_fill_level": 40.0,
        "footfall_index": 50.0,
        "recycling_participation": 30.0,
        "rainfall": 5.0,
        "public_event": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_invalid_recycling_above_80():
    payload = {
        "record_id": "TEST_REC",
        "households_served": 800,
        "commercial_units": 50,
        "days_since_collection": 2.0,
        "previous_fill_level": 40.0,
        "footfall_index": 50.0,
        "recycling_participation": 85.0,
        "rainfall": 5.0,
        "public_event": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_cli_script(tmp_path):
    sample_in = Path("data/waste_v1.csv")
    df_sample = pd.read_csv(sample_in).head(10).drop(columns=["collection_volume_m3"])
    in_csv = tmp_path / "unseen.csv"
    out_csv = tmp_path / "preds.csv"
    df_sample.to_csv(in_csv, index=False)

    out_df = run_predict(str(in_csv), str(out_csv))
    assert out_csv.exists()
    assert list(out_df.columns) == ["record_id", "prediction"]
    assert len(out_df) == 10
    assert (out_df["prediction"] >= 0.0).all()
