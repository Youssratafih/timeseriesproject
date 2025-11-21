# src/models/predict.py
import os
import joblib
import yaml
import numpy as np
import pandas as pd
import torch
from src.models.train_lstm import LSTMModel

def load_cfg():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)

cfg = load_cfg()
MODEL_DIR = cfg["paths"]["models_dir"]

def predict_xgb(feature_row):
    model = joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))
    X = feature_row.values.reshape(1, -1)
    pred = model.predict(X)
    return float(pred[0])

def predict_lstm(seq_array):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel(input_dim=seq_array.shape[1])
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "lstm_model.pt"), map_location=device))
    model.to(device).eval()
    with torch.no_grad():
        x = torch.tensor(seq_array[np.newaxis, ...], dtype=torch.float32).to(device)
        yhat = model(x).cpu().numpy().item()
    return float(yhat)

def predict_single(df_row, model_type="xgb", seq_for_lstm=None):
    if model_type == "xgb":
        return predict_xgb(df_row)
    elif model_type == "lstm":
        if seq_for_lstm is None:
            raise ValueError("seq_for_lstm required for lstm prediction")
        return predict_lstm(seq_for_lstm)
    else:
        raise ValueError("model_type must be 'xgb' or 'lstm'")
