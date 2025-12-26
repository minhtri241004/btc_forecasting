import json
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd
import google.generativeai as genai


# =====================================================
# PROMPT
# =====================================================
def build_prompt(context_df: pd.DataFrame, target_df: pd.DataFrame) -> str:
    payload = {
        "context": {
            "close": context_df["close"].round(2).tolist(),
            "return": context_df.filter(like="return_lag").iloc[:, 0].round(4).tolist(),
            "volatility": context_df["volatility"].round(4).tolist(),
            "rsi": context_df["rsi"].round(2).tolist(),
        },
        "targets": {
            "close": target_df["close"].round(2).tolist(),
            "return": target_df.filter(like="return_lag").iloc[:, 0].round(4).tolist(),
            "volatility": target_df["volatility"].round(4).tolist(),
            "rsi": target_df["rsi"].round(2).tolist(),
        },
    }

    return f"""
You are a crypto market feature generator.

TASK:
For EACH target day, generate:
- market_regime ∈ ["bull","bear","sideways"]
- risk_score ∈ [0,1]

STRICT RULES (VERY IMPORTANT):
- Output ONLY valid JSON
- NO explanation
- NO markdown
- NO text before or after
- MUST be a JSON ARRAY
- ARRAY length MUST be exactly {len(target_df)}

Valid output example:
[
  {{"market_regime":"bull","risk_score":0.72}},
  {{"market_regime":"sideways","risk_score":0.41}}
]

DATA:
{json.dumps(payload, ensure_ascii=False)}
"""


# =====================================================
# JSON PARSER
# =====================================================
def extract_json(text: str):
    text = text.strip()
    text = re.sub(r"```json|```", "", text).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        return json.loads(match.group())

    raise ValueError("No valid JSON array found")


# =====================================================
# LLM CALL
# =====================================================
def call_gemini(prompt: str, model_name: str):
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)

    if not response.text:
        raise ValueError("Empty response")

    return extract_json(response.text)


# =====================================================
# MAIN LOGIC
# =====================================================
def add_llm_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lf_cfg = cfg["llm_feature"]

    context_window = lf_cfg["context_window"]
    batch_size = lf_cfg["batch_size"]
    max_calls = lf_cfg["max_calls_this_run"]
    fallback = lf_cfg["fallback"]

    start_row = lf_cfg["start_row"]
    if start_row < context_window:
        raise ValueError(
            f"start_row ({start_row}) must be >= context_window ({context_window})"
        )

    # Ensure columns exist
    if "market_regime" not in df.columns:
        df["market_regime"] = np.nan
    if "llm_risk_score" not in df.columns:
        df["llm_risk_score"] = np.nan

    genai.configure(api_key=cfg["key"]["gemini_api_key"])
    model_name = cfg["model"]["LLM_model"]

    i = start_row
    call_count = 0

    while i < len(df) and call_count < max_calls:
        context_df = df.iloc[i - context_window : i]
        target_df = df.iloc[i : i + batch_size]

        prompt = build_prompt(context_df, target_df)

        try:
            result = call_gemini(prompt, model_name)
        except Exception as e:
            print(f"[LLM ERROR] {e} → fallback used")
            result = None

        start = i
        end = min(i + batch_size, len(df))

        if result is None or len(result) != (end - start):
            for idx in range(start, end):
                df.at[idx, "market_regime"] = fallback["market_regime"]
                df.at[idx, "llm_risk_score"] = fallback["risk_score"]
        else:
            for offset, r in enumerate(result):
                idx = start + offset
                df.at[idx, "market_regime"] = r.get(
                    "market_regime", fallback["market_regime"]
                )
                df.at[idx, "llm_risk_score"] = float(
                    r.get("risk_score", fallback["risk_score"])
                )

        call_count += 1
        print(
            f"[LLM] Call {call_count}/{max_calls} | Rows {start} → {end}"
        )

        i += batch_size
        time.sleep(max(12, 60 / lf_cfg["max_calls_per_minute"]))

    return df


# =====================================================
# ENTRY POINT
# =====================================================
def run_llm_feature(cfg: dict):
    print("Running LLM Feature Engineering (RESUMABLE MODE)...")

    input_path = Path(cfg["data"]["feature_file"])
    output_path = Path(cfg["paths"]["processed_data_dir"]) / "BTC_USD_features_llm.csv"

    df = pd.read_csv(input_path)
    time_col = cfg["data"]["time_column"]
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)

    # Resume logic
    if output_path.exists():
        df_old = pd.read_csv(output_path)
        df_old[time_col] = pd.to_datetime(df_old[time_col])

        df = df.merge(
            df_old[[time_col, "market_regime", "llm_risk_score"]],
            on=time_col,
            how="left",
        )
        
        df = df.iloc[32:].reset_index(drop=True)

        na_idx = df[df["market_regime"].isna()].index
        if len(na_idx) == 0:
            print("All rows already processed.")
            return

        start_row = max(
            int(na_idx.min()),
            cfg["llm_feature"]["context_window"],
        )

        cfg["llm_feature"]["start_row"] = start_row
        print(f"Resuming from row {start_row}")
    else:
        print("No existing LLM file → fresh run")

    df = add_llm_features(df, cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"LLM feature file updated: {output_path}")
    print(f"Current filled rows: {df['market_regime'].notna().sum()}/{len(df)}")