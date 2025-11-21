import sys
import os
# Ajout du chemin du projet + du dossier src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from src.models.train_lstm import LSTMModel



import pandas as pd
import numpy as np
import joblib
import yaml
import torch
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = (14,5)

from src.models.train_lstm import LSTMModel

# Charger la config
with open("src/config/config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

# Chemins
PROCESSED = cfg["data"]["processed_path"]
TARGET = cfg["data"]["target"]
DT_COL = cfg["data"]["datetime_col"]
MODELS_DIR = cfg["paths"]["models_dir"]

# Charger dataset prétraité
df = pd.read_parquet(PROCESSED)

# Split train/test
split = int(len(df) * 0.8)
X = df.drop(columns=[TARGET, DT_COL])
y = df[TARGET].values
dates = df[DT_COL].values

X_test = X.iloc[split:]
y_test = y[split:]
dates_test = dates[split:]

# =====================================================================================
# 1️⃣ VISUALISATION DE LA SÉRIE ORIGINALE
# =====================================================================================
plt.plot(df[DT_COL], df[TARGET], color="black")
plt.title("Electric Demand - Full dataset")
plt.ylabel("Electric demand")
plt.xlabel("Time")
plt.grid()
plt.show()

# =====================================================================================
# 2️⃣ PRÉDICTION XGBOOST VS RÉEL
# =====================================================================================
try:
    model_xgb = joblib.load(f"{MODELS_DIR}/xgb_model.pkl")
    pred_xgb = model_xgb.predict(X_test)

    plt.plot(dates_test[:500], y_test[:500], label="Real", linewidth=2)
    plt.plot(dates_test[:500], pred_xgb[:500], label="XGB Prediction", linestyle="--")
    plt.title("XGBoost Prediction vs Real (First 500 samples)")
    plt.xlabel("Time")
    plt.ylabel("Electric demand")
    plt.legend()
    plt.grid()
    plt.show()

except Exception as e:
    print("❌ Erreur XGBoost :", e)

# =====================================================================================
# 3️⃣ PRÉDICTION LSTM VS RÉEL
# =====================================================================================
try:
    seq_len = cfg["features"]["nlags"]
    input_dim = X.shape[1]

    model_lstm = LSTMModel(input_dim=input_dim)
    model_lstm.load_state_dict(torch.load(f"{MODELS_DIR}/lstm_model.pt", map_location="cpu"))
    model_lstm.eval()

    # Construire les séquences
    X_arr = X.values.astype("float32")
    sequences = []
    true_lstm = []

    for i in range(split, len(X_arr) - seq_len):
        sequences.append(X_arr[i:i + seq_len])
        true_lstm.append(y[i + seq_len])

    sequences = np.array(sequences)
    true_lstm = np.array(true_lstm)

    with torch.no_grad():
        preds_lstm = model_lstm(torch.tensor(sequences)).numpy().flatten()

    plt.plot(dates_test[:500], true_lstm[:500], label="Real", linewidth=2)
    plt.plot(dates_test[:500], preds_lstm[:500], label="LSTM Prediction", linestyle="--")
    plt.title("LSTM Prediction vs Real (First 500 samples)")
    plt.xlabel("Time")
    plt.ylabel("Electric demand")
    plt.legend()
    plt.grid()
    plt.show()

except Exception as e:
    print("❌ Erreur LSTM :", e)
