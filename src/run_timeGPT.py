import datetime
import shap
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from nixtla import NixtlaClient
from utilsforecast.losses import mae, smape
from utilsforecast.evaluation import evaluate

import warnings
warnings.filterwarnings('ignore')

def run_timeGPT(cfg: dict, llm: bool):
    print("Running timeGPT model...")

    # Initialize Nixtla client
    api_key = cfg["key"]["nixtla_api_key"]
    client = NixtlaClient(api_key=api_key)
    
    # Load feature data
    if llm:
        feature_file = cfg["data"]["feature_llm_file"]
    else:
        feature_file = cfg["data"]["feature_file"]

    df = pd.read_csv(feature_file)
    if llm:
        regime_map = {
            "bear": -1,
            "sideways": 0,
            "bull": 1
        }

        df["market_regime"] = df["market_regime"].map(regime_map)

    time_col = cfg["data"]["time_column"]
    df['id'] = 'BTC'
    df[time_col] = pd.to_datetime(df[time_col])

    # Split data into training and testing sets
    test_df = df.tail(8)
    input_df = df.drop(test_df.index).reset_index(drop=True)

    # Prepare exogenous variables
    future_exog = test_df[['datetime']]

    sma_7_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='sma_7'
    )
    sma_7_preds.rename(columns={"TimeGPT": "sma_7"}, inplace=True)

    sma_14_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='sma_14'
    )
    sma_14_preds.rename(columns={"TimeGPT": "sma_14"}, inplace=True)

    sma_30_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='sma_30'
    )
    sma_30_preds.rename(columns={"TimeGPT": "sma_30"}, inplace=True)

    ema_7_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='ema_7'
    )
    ema_7_preds.rename(columns={"TimeGPT": "ema_7"}, inplace=True)

    ema_14_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='ema_14'
    )
    ema_14_preds.rename(columns={"TimeGPT": "ema_14"}, inplace=True)

    ema_30_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='ema_30'
    )
    ema_30_preds.rename(columns={"TimeGPT": "ema_30"}, inplace=True)

    rsi_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='rsi'
    )
    rsi_preds.rename(columns={"TimeGPT": "rsi"}, inplace=True)

    volatility_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='volatility'
    )
    volatility_preds.rename(columns={"TimeGPT": "volatility"}, inplace=True)

    return_lag_1_preds = client.forecast(
        df=input_df,
        h=8,
        time_col='datetime',
        target_col='return_lag_1'
    )   
    return_lag_1_preds.rename(columns={"TimeGPT": "return_lag_1"}, inplace=True)

    if llm:
        market_regime_preds = client.forecast(
            df=input_df,
            h=8,
            time_col='datetime',
            target_col='market_regime'
        )   
        market_regime_preds.rename(columns={"TimeGPT": "market_regime"}, inplace=True)

        risk_score_preds = client.forecast(
            df=input_df,
            h=8,
            time_col='datetime',
            target_col='llm_risk_score'
        )   
        risk_score_preds.rename(columns={"TimeGPT": "llm_risk_score"}, inplace=True)

        # Merge LLM feature predictions
        future_exog = future_exog.merge(market_regime_preds, on='datetime')
        future_exog = future_exog.merge(risk_score_preds, on='datetime')

    # Combine all predictions
    future_exog = future_exog.merge(sma_7_preds, on='datetime')
    future_exog = future_exog.merge(sma_14_preds, on='datetime')
    future_exog = future_exog.merge(sma_30_preds, on='datetime')
    future_exog = future_exog.merge(ema_7_preds, on='datetime')
    future_exog = future_exog.merge(ema_14_preds, on='datetime')
    future_exog = future_exog.merge(ema_30_preds, on='datetime')
    future_exog = future_exog.merge(rsi_preds, on='datetime')
    future_exog = future_exog.merge(volatility_preds, on='datetime')
    future_exog = future_exog.merge(return_lag_1_preds, on='datetime')

    # Final forecast with exogenous variables
    preds_exog = client.forecast(
        df=input_df,
        X_df=future_exog,
        h=8,
        finetune_steps=100,
        finetune_depth=5,
        finetune_loss='mae',
        time_col='datetime',
        target_col='close',
        feature_contributions=True
    )
    preds_exog.rename(columns={"TimeGPT": "close_pred"}, inplace=True)

    # Evaluate exogenous variables
    output_forecast_dir = Path(cfg["paths"]["forecast_dir"])
    output_figures_dir = Path(cfg["paths"]["figure_dir"])   
    exog_shap = client.feature_contributions
    
    shap_columns = exog_shap.columns.difference(['unique_id', 'datetime', 'TimeGPT', 'base_value'])
    shap_values = exog_shap[shap_columns].values
    base_values = exog_shap['base_value'].values
    features = shap_columns

    shap_obj = shap.Explanation(values=shap_values, base_values=base_values, feature_names=features)

    shap.plots.bar(shap_obj, max_display=len(features), show=False)

    if llm:
        shap_fig_path = output_figures_dir / "timegpt_shap_bar_llm.png"
    else:
        shap_fig_path = output_figures_dir / "timegpt_shap_bar.png"
    plt.savefig(shap_fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved SHAP plot to {shap_fig_path}")

    # Evaluate results
    test_df = test_df.merge(preds_exog[['datetime', 'close_pred']], on='datetime')
    results_exog = evaluate(
        test_df,
        metrics=[mae, smape],
        models=['close_pred'],
        target_col='close',
        id_col='id'
    )

    plt.figure(figsize=(10, 6))
    plt.plot(test_df['datetime'], test_df['close'], label='Actual', marker='o')
    plt.plot(test_df['datetime'], test_df['close_pred'], label='Predicted', marker='o')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.title('TimeGPT with Exogenous Variables - Actual vs Predicted')
    plt.legend()
    plt.grid()
    plt.tight_layout()

    if llm:
        forecast_fig_path = output_figures_dir / "timegpt_actual_vs_pred_llm.png"
    else:
        forecast_fig_path = output_figures_dir / "timegpt_actual_vs_pred.png"
    plt.savefig(forecast_fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved forecast plot to {forecast_fig_path}")

    # Save results
    if llm:
        preds_exog_path = output_forecast_dir / "timegpt_preds_exog_llm.csv"
        shap_path = output_forecast_dir / "timegpt_exog_shap_llm.csv"
        metrics_path = output_forecast_dir / "timegpt_metrics_llm.csv"
    else:
        preds_exog_path = output_forecast_dir / "timegpt_preds_exog.csv"
        shap_path = output_forecast_dir / "timegpt_exog_shap.csv"
        metrics_path = output_forecast_dir / "timegpt_metrics.csv"

    preds_exog.to_csv(preds_exog_path, index=False)
    exog_shap.to_csv(shap_path, index=False)
    results_exog.to_csv(metrics_path, index=False)

    print(f"Saved forecasts to {preds_exog_path}")
    print(f"Saved SHAP values to {shap_path}")
    print(f"Saved metrics to {metrics_path}")