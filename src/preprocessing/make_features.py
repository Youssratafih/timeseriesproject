# src/preprocessing/make_features.py
import pandas as pd
import numpy as np
import yaml
import os
from sklearn.preprocessing import StandardScaler

def load_cfg():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def load_raw(path, dt_col):
    df = pd.read_csv(path)
    # some datasets have unnamed index column - drop if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df[dt_col] = pd.to_datetime(df[dt_col])
    df = df.sort_values(dt_col).set_index(dt_col)
    return df

def resample_and_impute(df, freq):
    # Ensure regular frequency and simple imputation
    df = df.resample(freq).mean()
    df = df.interpolate(method='time', limit_direction='both')
    return df

def add_time_features(df):
    df["hour"] = df.index.hour
    df["minute"] = df.index.minute
    df["dayofweek"] = df.index.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5,6]).astype(int)
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df

def create_lags(df, target, nlags):
    for i in range(1, nlags + 1):
        df[f"{target}_lag{i}"] = df[target].shift(i)
    return df

def create_rolling(df, target, windows):
    for w in windows:
        df[f"{target}_rollmean_{w}"] = df[target].rolling(window=w, min_periods=1).mean()
        df[f"{target}_rollstd_{w}"] = df[target].rolling(window=w, min_periods=1).std().fillna(0)
    return df

def scale_features(df, exclude_cols):
    cols = [c for c in df.columns if c not in exclude_cols]
    scaler = StandardScaler()
    df[cols] = scaler.fit_transform(df[cols])
    return df, scaler

def main():
    cfg = load_cfg()
    raw_path = cfg["data"]["raw_path"]
    processed_path = cfg["data"]["processed_path"]
    dt_col = cfg["data"]["datetime_col"]
    target = cfg["data"]["target"]
    freq = cfg["data"]["freq"]
    nlags = cfg["features"]["nlags"]
    windows = cfg["features"]["rolling_windows"]

    df = load_raw(raw_path, dt_col)
    df = resample_and_impute(df, freq)
    df = add_time_features(df)
    df = create_lags(df, target, nlags)
    df = create_rolling(df, target, windows)

    # drop any rows with NA from lags
    df = df.dropna()

    # scale everything except index and target (we keep target scaled as well for some models? we'll keep target as is)
    exclude = [target]
    df_scaled, scaler = scale_features(df, exclude)

    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df_scaled.to_parquet(processed_path)
    print(f"Saved processed data to {processed_path}")

if __name__ == "__main__":
    main()
