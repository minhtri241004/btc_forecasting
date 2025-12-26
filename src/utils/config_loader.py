import yaml
import os


def load_config(config_path: str = "config.yaml") -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _validate_config(cfg)
    _prepare_directories(cfg)
    _setup_api_keys(cfg)

    return cfg

def _validate_config(cfg: dict):
    required_sections = [
        "project",
        "paths",
        "data",
        "feature_engineering",
        "key",
        "model"
    ]

    for section in required_sections:
        if section not in cfg:
            raise KeyError(f"Missing required config section: '{section}'")

    # =========================
    # DATA
    # =========================
    data_keys = ["raw_file", "feature_file", "time_column", "target_column"]
    for key in data_keys:
        if key not in cfg["data"]:
            raise KeyError(f"Missing data config key: '{key}'")

    # =========================
    # FEATURE ENGINEERING
    # =========================
    fe_keys = [
        "sma_windows",
        "ema_windows",
        "rsi_period",
        "volatility_window",
        "return_lag"
    ]
    for key in fe_keys:
        if key not in cfg["feature_engineering"]:
            raise KeyError(f"Missing feature_engineering key: '{key}'")

    # =========================
    # API KEYS
    # =========================
    key_cfg = cfg["key"]
    if "gemini_api_key" not in key_cfg:
        raise KeyError("Missing Gemini API key in config")
    if "nixtla_api_key" not in key_cfg:
        raise KeyError("Missing Nixtla API key in config")

    # =========================
    # MODEL
    # =========================
    if "LLM_model" not in cfg["model"]:
        raise KeyError("Missing LLM_model in model config")

    # =========================
    # LLM FEATURE (NEW)
    # =========================
    if "llm_feature" in cfg and cfg["llm_feature"].get("enabled", False):
        lf = cfg["llm_feature"]

        required_lf_keys = [
            "context_window",
            "batch_size",
            "max_calls_per_day",
            "max_calls_per_minute",
            "fallback"
        ]

        for k in required_lf_keys:
            if k not in lf:
                raise KeyError(f"Missing llm_feature key: '{k}'")

        # Validate fallback
        fb = lf["fallback"]
        if "market_regime" not in fb or "risk_score" not in fb:
            raise KeyError("Fallback must contain market_regime and risk_score")

def _setup_api_keys(cfg: dict):
    os.environ["GOOGLE_API_KEY"] = cfg["key"]["gemini_api_key"]
    os.environ["NIXTLA_API_KEY"] = cfg["key"]["nixtla_api_key"]

def _prepare_directories(cfg: dict):
    """
    Create directories if they do not exist.
    """
    path_cfg = cfg["paths"]

    dirs = [
        path_cfg["data_dir"],
        path_cfg["raw_data_dir"],
        path_cfg["processed_data_dir"],
        path_cfg["output_dir"],
        path_cfg["figure_dir"],
        path_cfg["forecast_dir"],
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)