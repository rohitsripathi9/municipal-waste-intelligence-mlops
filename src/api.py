from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.features import build_features

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "artifacts" / "model.joblib"

app = FastAPI(title="Municipal Waste Collection Volume API")
_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Frozen model not found at {MODEL_PATH}")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class WastePredictionRequest(BaseModel):
    record_id: str | None = None
    households_served: int
    commercial_units: int = Field(ge=0)
    days_since_collection: float = Field(gt=0)
    previous_fill_level: float = Field(ge=0, le=100)
    footfall_index: float = Field(ge=0)
    recycling_participation: float = Field(ge=0)
    rainfall: float = Field(ge=0)
    public_event: int = Field(ge=0, le=1)

    @field_validator("households_served")
    @classmethod
    def check_households(cls, v):
        if v < 0:
            raise ValueError("households_served cannot be negative")
        return v

    @field_validator("recycling_participation")
    @classmethod
    def check_recycling(cls, v):
        if v > 80.0:
            raise ValueError("recycling_participation cannot exceed 80%")
        return v


@app.get("/health")
def health():
    bundle = get_bundle()
    return {
        "status": "ok",
        "model_name": bundle["model_name"],
        "registered_model": bundle["registered_model_name"],
        "registered_version": bundle["registered_model_version"],
        "frozen": bundle["frozen"],
    }


@app.post("/predict")
def predict(payload: WastePredictionRequest):
    try:
        bundle = get_bundle()
        raw_df = pd.DataFrame([payload.model_dump(exclude={"record_id"})])
        feat_df = build_features(raw_df)
        cols = bundle["feature_columns"]
        pred = float(bundle["pipeline"].predict(feat_df[cols])[0])
        pred = max(0.0, pred)
        return {
            "record_id": payload.record_id,
            "predicted_collection_volume_m3": round(pred, 4),
            "unit": "cubic_metres",
            "model_name": bundle["model_name"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
