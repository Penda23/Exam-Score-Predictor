"""Run the full pipeline: data preparation -> model training and evaluation.

Usage:
    python main.py
    python main.py --config path/to/config.yaml
"""

import argparse

import yaml

from src.data_preparation import run_data_preparation
from src.model_training import run_model_training


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Predict O-level maths scores.")
    parser.add_argument('--config', default='src/config.yaml',
                        help="Path to the YAML config file (default: src/config.yaml)")
    args = parser.parse_args()

    config = load_config(args.config)

    print("=" * 60)
    print("STEP 1: Data preparation")
    print("=" * 60)
    X, y, X_train, X_test, y_train, y_test = run_data_preparation(config)

    print("\n" + "=" * 60)
    print("STEP 2: Model training and evaluation")
    print("=" * 60)
    run_model_training(config, X, y, X_train, X_test, y_train, y_test)


if __name__ == '__main__':
    main()
