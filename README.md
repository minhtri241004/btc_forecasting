# 🚀 BTC Forecasting with LLM & TimeGPT

This project explores **Bitcoin price forecasting (BTC/USD)** by combining:

* Traditional **technical indicators**
* **Large Language Models (LLM)** for contextual market features
* **TimeGPT (Nixtla)** for time-series forecasting
* **SHAP explainability** for feature contribution analysis

The goal is to investigate whether **LLM-generated market context features** can improve the forecasting performance of TimeGPT.

---

# 📌 Project Objectives

This project aims to:

1. Build an **end-to-end BTC forecasting pipeline**
2. Compare forecasting performance between:

   * **TimeGPT without LLM features**
   * **TimeGPT with LLM features**
3. Analyze **feature contributions using SHAP**
4. Design a **resumable pipeline** to avoid wasting API quota

---

# 🧠 Project Pipeline

```
Raw BTC Data
   │
   ▼
Feature Engineering
(SMA, EMA, RSI, Volatility, Returns)
   │
   ├──► LLM Feature Generator (Gemini)
   │       ├─ market_regime  → bear / sideways / bull
   │       └─ llm_risk_score → [0,1]
   │
   ▼
TimeGPT Forecasting (Nixtla)
   │
   ├─ Without LLM features
   └─ With LLM features
   │
   ▼
Evaluation + SHAP Analysis
```

---

# 📂 Project Structure

```
btc_forecasting/
│
├── data/
│   ├── raw/
│   │   └── BTC_USD.csv
│   │
│   └── processed/
│       ├── BTC_USD_features.csv
│       └── BTC_USD_features_llm.csv
│
├── src/
│   ├── feature_engineering.py
│   ├── llm_feature.py
│   ├── run_timeGPT.py
│   └── utils/
│
├── outputs/
│   ├── forecasts/
│   └── figures/
│
├── config.yaml
├── main.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Feature Engineering

## 1️⃣ Technical Indicators

The following indicators are generated from BTC price data:

* **SMA**: sma_7, sma_14, sma_30
* **EMA**: ema_7, ema_14, ema_30
* **RSI**
* **Volatility**
* **Return lag**
* **Time-based features**

| Feature | Description  |
| ------- | ------------ |
| day     | day of month |
| week    | week of year |
| month   | month index  |
| year    | year         |

---

## 🤖 LLM Generated Features

Market context features generated using **Gemini (Google AI Studio)**.

| Feature        | Description                                                     |
| -------------- | --------------------------------------------------------------- |
| market_regime  | Market regime classification: bear (-1), sideways (0), bull (1) |
| llm_risk_score | Market risk estimation ∈ [0,1]                                  |

### LLM Input

* Historical BTC price
* Return
* Volatility
* RSI

### LLM Output

Normalized JSON output:

```
[
  {
    "date": "2023-01-01",
    "market_regime": 1,
    "llm_risk_score": 0.32
  }
]
```

### LLM Design

The LLM pipeline supports:

* **Batch processing**
* **Context window**
* **Resume when API quota is exceeded**
* **Output validation + fallback**

File:

```
src/llm_feature.py
```

---

# ⏳ Time Series Forecasting (TimeGPT)

Model used:

**TimeGPT — Nixtla**

Forecast horizon:

```
h = 8
```

Two experiment settings:

### 1️⃣ TimeGPT without LLM features

```
python main.py --run_timeGPT
```

### 2️⃣ TimeGPT with LLM features

```
python main.py --run_timeGPT --llm
```

---

# 📊 Evaluation

Two metrics are used:

| Metric | Description                              |
| ------ | ---------------------------------------- |
| MAE    | Mean Absolute Error                      |
| SMAPE  | Symmetric Mean Absolute Percentage Error |

---

# 🔎 Explainability (SHAP)

We analyze **feature contributions** to understand which variables drive predictions.

Generated outputs:

* **SHAP values (CSV)**
* **SHAP bar plots**

Example outputs:

```
outputs/
│
├── forecasts/
│   ├── timegpt_preds_exog.csv
│   ├── timegpt_preds_exog_llm.csv
│   ├── timegpt_exog_shap.csv
│   ├── timegpt_exog_shap_llm.csv
│   ├── timegpt_metrics.csv
│   └── timegpt_metrics_llm.csv
│
└── figures/
    ├── timegpt_actual_vs_pred.png
    ├── timegpt_actual_vs_pred_llm.png
    ├── timegpt_shap_bar.png
    └── timegpt_shap_bar_llm.png
```

---

# ⚡ Quick Start

## 1️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## 2️⃣ Feature Engineering

```
python main.py --feature_engineering
```

This step generates:

```
BTC_USD_features.csv
```

---

## 3️⃣ Generate LLM Features (Gemini)

```
python main.py --llm_feature
```

This step generates:

```
BTC_USD_features_llm.csv
```

Supports **resume when API quota is exceeded**.

---

## 4️⃣ Run TimeGPT Forecasting

### Without LLM features

```
python main.py --run_timeGPT
```

### With LLM features

```
python main.py --run_timeGPT --llm
```

---

# 📈 Expected Results

This project evaluates whether **LLM-generated market context features** can improve BTC price forecasting.

Comparison:

| Model         | Features                            |
| ------------- | ----------------------------------- |
| TimeGPT       | Technical indicators                |
| TimeGPT + LLM | Technical indicators + LLM features |

Results include:

* Forecast plots
* SHAP feature importance
* MAE / SMAPE comparison

---

# 🔮 Future Improvements

Possible future work:

* Add **news sentiment features**
* Use **Crypto Twitter sentiment**
* Apply **RAG-based market context retrieval**
* Compare with other models:

  * Transformer
  * TFT (Temporal Fusion Transformer)
  * PatchTST

---

# 👨‍💻 Author

Ngô Phan Minh Trí.

---
