===============================================
------BTC Forecasting with LLM & TimeGPT------
===============================================

Dự án này tập trung vào "dự báo giá Bitcoin (BTC/USD)" bằng cách kết hợp:

1. Feature engineering truyền thống (technical indicators)
2. LLM (Gemini) để sinh feature ngữ cảnh thị trường
3. TimeGPT (Nixtla) để dự báo chuỗi thời gian với exogenous variables
4. Phân tích "feature contributions (SHAP)" để giải thích mô hình


===============================================
        ------Mục tiêu dự án------
===============================================

1. Xây dựng pipeline dự báo giá BTC end-to-end
2. So sánh hiệu quả giữa:
   * TimeGPT "không dùng LLM features"
   * TimeGPT "có dùng LLM features"
3. Phân tích mức độ đóng góp của từng feature (kể cả LLM feature)
4. Thiết kế hệ thống "resumable & tiết kiệm quota API"


===============================================
        ------Tổng quan pipeline------
===============================================

Raw BTC Data
   │
   ▼
Feature Engineering (SMA, EMA, RSI, Volatility, Return, ...)
   │
   ├──► LLM Feature Generator (Gemini)
   │        ├─ market_regime (bear / sideways / bull)
   │        └─ llm_risk_score ∈ [0, 1]
   │
   ▼
TimeGPT Forecasting (Nixtla)
   │
   ├─ Không dùng LLM features
   └─ Có dùng LLM features
   │
   ▼
Evaluation + SHAP Analysis


===============================================
        ------Cấu trúc thư mục------
===============================================

btc_forecasting/
├── data/
│   ├── raw/
│   │   ├── BTC_USD.csv       # File csv thô
│   ├── processed/            
│   │   ├── BTC_USD_features.csv     # Đã thêm features
│   │   └── BTC_USD_features_llm.csv   # Đã thêm features + features_llm
│
├── src/
│   ├── feature_engineering.py   # Sinh technical indicators
│   ├── llm_feature.py           # Sinh LLM features (Gemini)
│   ├── run_timeGPT.py           # Chạy TimeGPT + SHAP
│   └── utils/
│
├── outputs/
│   ├── forecasts/               # CSV kết quả forecast & metrics
│   └── figures/                 # Biểu đồ & SHAP plots
│
├── config.yaml                  # Cấu hình project
├── main.py                      # Entry point
├── requirements.txt                      # Yêu cầu thư viện            
└── README.md


===============================================
        ------Feature Engineering------
===============================================

1. Technical features

- sma_7, sma_14, sma_30
- ema_7, ema_14, ema_30
- rsi
- volatility
- return_lag_1
- Time features: day, week, month, year

2. LLM-generated features (Gemini)

| Feature          | Mô tả                                                |
| ---------------- | ---------------------------------------------------- |
| market_regime  | Regime thị trường: bear (-1), sideways (0), bull (1) |
| llm_risk_score | Đánh giá rủi ro thị trường ∈ [0,1]                   |

- LLM feature được sinh theo "batch + context window" và hỗ trợ "resume khi hết quota".


===============================================
        ------LLM Feature Generator------
===============================================

- Model: "Gemini (Google AI Studio)"
- Input:
  + Context window: giá, return, volatility, RSI trong quá khứ
  + Target window: các ngày cần sinh feature
- Output: JSON array chuẩn hóa
- Cơ chế fallback khi lỗi hoặc output không hợp lệ

File: src/llm_feature.py


===============================================
        ------TimeGPT Forecasting------
===============================================

- Model: "TimeGPT (Nixtla)"
- Horizon: h = 8
- Có 2 chế độ:

1. Không dùng LLM features
bash
python main.py --run_timeGPT

2. Có dùng LLM features
bash
python main.py --run_timeGPT --llm


===============================================
    ------Evaluation & Explainability------
===============================================

1. Metrics
- MAE
- SMAPE

2. SHAP (Feature Contributions)

- Phân tích mức độ đóng góp của từng feature vào dự báo
- Lưu cả:
  + CSV SHAP values
  + SHAP bar plot

Output:

outputs/
├── forecasts/
│   ├── timegpt_preds_exog.csv
│   ├── timegpt_preds_exog_llm.csv
│   ├── timegpt_exog_shap.csv
│   ├── timegpt_exog_shap_llm.csv
│   └── timegpt_metrics.csv
│   └── timegpt_metrics_llm.csv
│
├── figures/
│   ├── timegpt_actual_vs_pred.png
│   ├── timegpt_actual_vs_pred_llm.png
│   └── timegpt_shap_bar.png
│   └── timegpt_shap_bar_llm.png


===============================================
        ------Cách chạy nhanh------
===============================================

1. Feature engineering
python main.py --feature_engineering

2. Sinh LLM features (lưu ý: có thể resume)
python main.py --llm_feature

3. TimeGPT không dùng LLM   # Thay đổi boolean trong main.py để chạy llm
python main.py --run_timeGPT 