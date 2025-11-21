# src/app/api.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
from src.models.predict import predict_single
import yaml

with open("src/config/config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

app = FastAPI(title="Energy Forecast API")

class PredictRequest(BaseModel):
    features: List[float]            # one row of features (same order as processed parquet columns minus target)
    model: Optional[str] = "xgb"
    seq_for_lstm: Optional[List[List[float]]] = None  # optional sequence for LSTM (list of timesteps)

@app.get("/")
def root():
    return {"status": "ok", "model_types": ["xgb", "lstm"]}

@app.post("/predict")
def predict(req: PredictRequest):
    # convert to pandas Series
    s = pd.Series(req.features)
    seq = None
    if req.seq_for_lstm is not None:
        seq = pd.DataFrame(req.seq_for_lstm).values.astype(float)
    yhat = predict_single(s, model_type=req.model, seq_for_lstm=seq)
    return {"prediction": float(yhat), "model": req.model}
