# src/models/train_garch.py
import yaml
import pandas as pd
import os
import joblib
from arch import arch_model

def load_cfg():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_cfg()
    df = pd.read_parquet(cfg["data"]["processed_path"])
    target = cfg["data"]["target"]
    model_dir = cfg["paths"]["models_dir"]
    os.makedirs(model_dir, exist_ok=True)

    # GARCH often modeled on returns/differences; here we use diff
    series = df[target].diff().dropna()

    am = arch_model(series, vol="GARCH", p=1, q=1, mean="Zero", dist="normal")
    res = am.fit(disp="off")
    joblib.dump(res, os.path.join(model_dir, "garch_model.pkl"))
    print("Saved GARCH model to", model_dir)

if __name__ == "__main__":
    main()
