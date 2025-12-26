import argparse
from src.utils.config_loader import load_config
from src.feature_engineering import run_feature_engineering
from src.llm_feature import run_llm_feature
from src.run_timeGPT import run_timeGPT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BTC Forecasting Pipeline")

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml"
    )

    parser.add_argument(
        "--feature_engineering",
        action="store_true"
    )

    parser.add_argument(
        "--llm_feature",
        action="store_true"
    )

    parser.add_argument(
        "--run_timeGPT",
        action="store_true"
    )

    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.feature_engineering:
        run_feature_engineering(cfg)

    if args.llm_feature:
        run_llm_feature(cfg)

    if args.run_timeGPT:
        run_timeGPT(cfg, True)
