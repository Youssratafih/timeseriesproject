# src/models/train_xgboost.py
import pandas as pd
import joblib
import yaml
import os
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import numpy as np

def load_cfg():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_cfg()
    df = pd.read_parquet(cfg["data"]["processed_path"])
    dt_col = cfg["data"]["datetime_col"]
    target = cfg["data"]["target"]
    model_dir = cfg["paths"]["models_dir"]
    os.makedirs(model_dir, exist_ok=True)

    X = df.drop(columns=[target])
    y = df[target].values

    # time-based train/test split (80/20)
    split = int(0.8 * len(df))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y[:split], y[split:]

    params = cfg["training"]["xgboost"]
    model = XGBRegressor(**params, random_state=cfg["training"]["random_seed"], verbosity=0)
    model.fit(X_train, y_train)

    # evaluate
    pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"XGBoost RMSE on test: {rmse:.3f}")

    joblib.dump(model, os.path.join(model_dir, "xgb_model.pkl"))
    print(f"Saved model to {model_dir}/xgb_model.pkl")

if __name__ == "__main__":
    main()
