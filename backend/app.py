from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model import FEATURES, ExplainableModel

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(title="XAI Predict Dashboard")
model = ExplainableModel()


class PredictRequest(BaseModel):
    values: list[float] = Field(..., description="Feature values in the order of /api/features")


@app.get("/api/health")
def health():
    return {"status": "ok", "train_accuracy": round(model.train_accuracy, 4)}


@app.get("/api/features")
def features():
    return model.feature_info()


@app.post("/api/predict")
def predict(req: PredictRequest):
    if len(req.values) != len(FEATURES):
        raise HTTPException(422, f"expected {len(FEATURES)} values, got {len(req.values)}")
    return model.explain(req.values).__dict__


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
