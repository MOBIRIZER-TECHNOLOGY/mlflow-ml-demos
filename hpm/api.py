"""House price API.

    fastapi dev hpm/api.py           # local, auto-reload
    GET  /health   -> is a model loaded, and which version
    POST /predict  -> prices for 1 to 1,000 block groups

Input ranges are checked before the model sees them, so a typo such as
latitude 340 gets a clear 422 error instead of a confident wrong price.
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from hpm import config

MODEL_DIR = Path(os.environ.get("HPM_MODEL_DIR", config.MODEL_DIR))
PRICE_CAP = 5.0  # the training target is capped at $500k (see data/README.md)
state = {}


@asynccontextmanager
async def lifespan(app):
    # Load once at start-up, not on every request.
    try:
        # joblib unpickles: safe here only because model/ is written by our own
        # pipeline (hpm.export) and baked into the image, never uploaded by users.
        state["model"] = joblib.load(MODEL_DIR / "model.joblib")
        state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    except FileNotFoundError:
        state.clear()  # start anyway; /health reports "no model" so the probe fails
    yield
    state.clear()


app = FastAPI(title="House price API", version="1.0", lifespan=lifespan)


class House(BaseModel):
    """One California census block group. Ranges match the training data checks."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "median_income": 8.3, "house_age": 41, "avg_rooms": 6.98, "avg_bedrooms": 1.02,
        "population": 322, "avg_occupancy": 2.56, "latitude": 37.88, "longitude": -122.23,
    }})

    median_income: float = Field(gt=0, le=20, description="$10,000s")
    house_age: float = Field(ge=0, le=100)
    avg_rooms: float = Field(gt=0, le=200)
    avg_bedrooms: float = Field(gt=0, le=50)
    population: float = Field(gt=0, le=50_000)
    avg_occupancy: float = Field(gt=0, le=2_000)
    latitude: float = Field(ge=32, le=42.5)
    longitude: float = Field(ge=-125, le=-114)


class PredictRequest(BaseModel):
    houses: list[House] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    price_usd: float
    at_cap: bool  # True when the true price may be above $500k


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


@app.get("/health")
def health():
    if "model" not in state:
        raise HTTPException(503, "no model loaded")
    meta = state["meta"]
    return {"status": "ok", "model_version": meta["version"], "algorithm": meta["algorithm"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if "model" not in state:
        raise HTTPException(503, "no model loaded")
    X = pd.DataFrame([h.model_dump() for h in req.houses])[config.FEATURES]
    raw = state["model"].predict(X).clip(0, PRICE_CAP)
    return {
        "model_version": state["meta"]["version"],
        "predictions": [{"price_usd": round(float(p) * 100_000, 2), "at_cap": bool(p >= 4.9)}
                        for p in raw],
    }
