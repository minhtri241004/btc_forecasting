import pandas as pd
import numpy as np
from pathlib import Path


def add_technical_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fe_cfg = cfg["feature_engineering"]
    target = cfg["data"]["target_column"]

    # ===== SMA =====
    for w in fe_cfg["sma_windows"]:
        df[f"sma_{w}"] = df[target].rolling(window=w).mean()

    # ===== EMA =====
    for w in fe_cfg["ema_windows"]:
        df[f"ema_{w}"] = df[target].ewm(span=w, adjust=False).mean()

    # ===== RSI =====
    delta = df[target].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(fe_cfg["rsi_period"]).mean()
    avg_loss = loss.rolling(fe_cfg["rsi_period"]).mean()

    rs = avg_gain / (avg_loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    # ===== Volatility =====
    df["volatility"] = df[target].rolling(
        fe_cfg["volatility_window"]
    ).std()

    # ===== Returns =====
    lag = fe_cfg["return_lag"]
    df[f"return_lag_{lag}"] = df[target].pct_change(lag)

    return df


def add_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df["day"] = df[time_col].dt.day
    df["dayofweek"] = df[time_col].dt.dayofweek
    df["week"] = df[time_col].dt.isocalendar().week.astype(int)
    df["month"] = df[time_col].dt.month
    df["year"] = df[time_col].dt.year
    return df


def run_feature_engineering(cfg: dict):
    print("Running Feature Engineering...")

    # ===== PATHS =====
    raw_file = Path(cfg["data"]["raw_file"])
    feature_file = Path(cfg["data"]["feature_file"])
    feature_file.parent.mkdir(parents=True, exist_ok=True)

    time_col = cfg["data"]["time_column"]

    # ===== LOAD DATA =====
    df = pd.read_csv(raw_file)
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)

    # ===== FEATURE ENGINEERING =====
    df = add_technical_indicators(df, cfg)

    if cfg["feature_engineering"]["add_time_features"]:
        df = add_time_features(df, time_col)

    # ===== CLEAN =====
    df = df.dropna().reset_index(drop=True)

    # ===== SAVE =====
    df.to_csv(feature_file, index=False)
    print(f"Feature file saved to: {feature_file}")
    print(f"Final shape: {df.shape}")
