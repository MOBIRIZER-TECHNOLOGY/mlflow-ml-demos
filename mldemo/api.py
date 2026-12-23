"""One API for all four champions, plus the demo page.

    python -m uvicorn mldemo.api:app --port 8000      then open http://localhost:8000

GET  /                      demo page
GET  /health                which champions are loaded (used by Docker and Kubernetes probes)
GET  /models                champion scores from models/champions.json
GET  /examples/{task}       a real row to try (tumour or wine)
GET  /drift                 latest drift report page (Evidently)
POST /predict/house         regression
POST /predict/tumour        classification
POST /predict/wine          clustering
POST /rl/episode            run the learned agent once on the grid
"""

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from mldemo import reinforcement as rl

MODELS = Path(os.environ.get("MLDEMO_MODELS_DIR", Path(__file__).parent.parent / "models"))
PAGE = Path(__file__).parent.parent / "static" / "index.html"
# Every house request is appended here for drift monitoring (mldemo.drift).
# Docker and Kubernetes point this at /tmp, the only writable place there.
LOG_DIR = Path(os.environ.get("MLDEMO_LOG_DIR", Path(__file__).parent.parent / "logs"))
DRIFT_REPORT = Path(__file__).parent.parent / "reports" / "drift_report.html"
_log_lock = threading.Lock()
state = {}


LOG_MAX_BYTES = 20 * 2**20   # rotate at 20 MB, keep one old file: at most ~40 MB on disk


def log_request(features, prediction):
    """Append one JSON line. A logging problem must never fail a prediction."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / "requests.jsonl"
        line = json.dumps({"ts": time.time(), "features": features, "prediction": prediction})
        with _log_lock:
            if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
                path.replace(path.with_suffix(".jsonl.1"))   # overwrites the older backup
            with open(path, "a") as f:
                f.write(line + "\n")
    except OSError as e:
        print(f"request log failed: {e}", flush=True)


@asynccontextmanager
async def lifespan(app):
    # Load once at start-up. joblib unpickles, which is safe here only because
    # models/ is written by our own training pipeline, never uploaded by users.
    state["meta"] = json.loads((MODELS / "champions.json").read_text())
    for task in state["meta"]:
        state[task] = joblib.load(MODELS / f"{task}.joblib")
    yield
    state.clear()


app = FastAPI(title="ML demos", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    # Production basic: log every request with its latency.
    t0 = time.perf_counter()
    response = await call_next(request)
    print(f"{request.method} {request.url.path} {response.status_code} "
          f"{(time.perf_counter() - t0) * 1000:.1f}ms", flush=True)
    return response


def need(task):
    if task not in state:
        raise HTTPException(503, f"no {task} model loaded")
    return state[task]


class House(BaseModel):
    # Ranges match the cleaning rules, so bad input gets a 422, not a wrong price.
    model_config = ConfigDict(extra="forbid")
    median_income: float = Field(gt=0, le=20, description="$10,000s")
    house_age: float = Field(ge=0, le=100)
    avg_rooms: float = Field(gt=0, le=200)
    avg_bedrooms: float = Field(gt=0, le=50)
    population: float = Field(ge=1, le=50_000)
    avg_occupancy: float = Field(gt=0, le=2_000)
    latitude: float = Field(ge=32, le=42.5)
    longitude: float = Field(ge=-125, le=-114)


class Features(BaseModel):
    features: dict[str, float]


def frame(task, features):
    names = state["meta"][task]["features"]
    missing = set(names) - set(features)
    if missing:
        raise HTTPException(422, f"missing features: {sorted(missing)[:5]}")
    return pd.DataFrame([features])[names]


@app.get("/")
def page():
    return FileResponse(PAGE)


@app.get("/drift")
def drift_report():
    """The latest Evidently report, written by `python -m mldemo.drift`."""
    if not DRIFT_REPORT.exists():
        raise HTTPException(404, "no drift report yet: run python -m mldemo.drift")
    return FileResponse(DRIFT_REPORT)


@app.get("/health")
def health():
    loaded = [t for t in ("regression", "classification", "clustering", "reinforcement")
              if t in state]
    if not loaded:
        raise HTTPException(503, "no models loaded")
    return {"status": "ok", "models": {t: state["meta"][t]["algorithm"] for t in loaded}}


@app.get("/models")
def models():
    return {t: {k: v for k, v in m.items() if k != "features"} for t, m in state["meta"].items()}


@app.get("/examples/{task}")
def example(task: str, seed: int = 0):
    from sklearn.datasets import load_breast_cancer, load_wine
    if task == "tumour":
        d = load_breast_cancer(as_frame=True)
        label = lambda y: "malignant" if y == 0 else "benign"  # noqa: E731
    elif task == "wine":
        d = load_wine(as_frame=True)
        label = lambda y: f"variety {y}"  # noqa: E731
    else:
        raise HTTPException(404, "task is tumour or wine")
    i = np.random.default_rng(seed).integers(len(d.data))
    return {"features": d.data.iloc[i].round(4).to_dict(), "true_label": label(int(d.target.iloc[i]))}


@app.post("/predict/house")
def predict_house(h: House):
    model = need("regression")
    price = float(np.clip(model.predict(pd.DataFrame([h.model_dump()]))[0], 0, 5.0))
    log_request(h.model_dump(), price)
    return {"price_usd": round(price * 100_000), "model": state["meta"]["regression"]["algorithm"],
            "note": "training prices are capped at $500,000" if price >= 4.9 else None}


@app.post("/predict/tumour")
def predict_tumour(body: Features):
    model = need("classification")
    p = float(model.predict_proba(frame("classification", body.features))[0, 1])
    return {"malignant_probability": round(p, 4), "prediction": "malignant" if p >= 0.5 else "benign",
            "model": state["meta"]["classification"]["algorithm"]}


@app.post("/predict/wine")
def predict_wine(body: Features):
    model = need("clustering")
    cluster = int(model.predict(frame("clustering", body.features))[0])
    sizes = state["meta"]["clustering"]["cluster_sizes"]
    return {"cluster": cluster, "cluster_size": sizes[cluster], "clusters": len(sizes)}


class EpisodeRequest(BaseModel):
    seed: int = Field(default=0, ge=0)
    slippery: bool = True


@app.post("/rl/episode")
def rl_episode(req: EpisodeRequest):
    q = need("reinforcement")["q_table"]
    rng = np.random.default_rng(req.seed)
    reward, path, success = rl.episode(lambda s: int(q[s].argmax()), rng,
                                       slip=rl.SLIP if req.slippery else 0.0)
    return {"reward": reward, "steps": len(path) - 1, "reached_goal": success,
            "path": [divmod(s, rl.N) for s in path], "layout": rl.LAYOUT,
            "policy": rl.policy_grid(q)}
