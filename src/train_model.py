"""Train model and write pickle/model.pkl.

  python src/train_model.py --data-dir ./data --model-out ./pickle/model.pkl
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss

# Allow running as script from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_features import build_features
from predict import FEATURE_COLUMNS, ProbabilisticForecaster


def time_split(df: pd.DataFrame, valid_frac: float = 0.2):
    df = df.sort_values("date").reset_index(drop=True)
    cut = int(len(df) * (1.0 - valid_frac))
    cut = max(cut, 1)
    cut = min(cut, len(df) - 1) if len(df) > 1 else 1
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def evaluate(forecaster: ProbabilisticForecaster, valid: pd.DataFrame) -> dict:
    if valid.empty:
        return {}
    preds = forecaster.predict_range(valid)
    y = valid["revenue"].astype(float).clip(lower=0).values
    lower = preds["predicted_revenue_lower"].values
    median = preds["predicted_revenue_median"].values
    upper = preds["predicted_revenue_upper"].values
    coverage = float(np.mean((y >= lower) & (y <= upper)))
    mae = float(np.mean(np.abs(y - median)))
    # Pinball on original scale for interpretability
    pb10 = float(mean_pinball_loss(y, lower, alpha=0.10))
    pb50 = float(mean_pinball_loss(y, median, alpha=0.50))
    pb90 = float(mean_pinball_loss(y, upper, alpha=0.90))
    return {
        "n_valid": int(len(valid)),
        "mae_median": mae,
        "pinball_p10": pb10,
        "pinball_p50": pb50,
        "pinball_p90": pb90,
        "coverage_p10_p90": coverage,
        "actual_roas": float(y.sum() / max(valid["spend"].sum(), 1e-9)),
        "pred_roas_median": float(median.sum() / max(valid["spend"].sum(), 1e-9)),
    }


def train_and_save(
    data_dir: str,
    model_out: str,
    random_state: int = 42,
) -> tuple[ProbabilisticForecaster, dict, pd.DataFrame]:
    daily, campaign = build_features(data_dir)
    train_df, valid_df = time_split(daily, valid_frac=0.2)

    forecaster = ProbabilisticForecaster(random_state=random_state)
    forecaster.train(train_df, target_col="revenue")

    # Refit on full history for production artifact (after reporting holdout metrics)
    metrics = evaluate(forecaster, valid_df)
    production = ProbabilisticForecaster(random_state=random_state)
    production.train(daily, target_col="revenue")

    os.makedirs(os.path.dirname(model_out) or ".", exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(production, f)

    summary = {
        "n_daily": int(len(daily)),
        "n_campaign_rows": int(len(campaign)),
        "feature_columns": list(FEATURE_COLUMNS),
        "holdout_metrics": metrics,
        "train_spend": float(daily["spend"].sum()),
        "train_revenue": float(daily["revenue"].sum()),
        "train_roas": float(daily["revenue"].sum() / max(daily["spend"].sum(), 1e-9)),
        "model_path": model_out,
    }
    return production, summary, daily


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--model-out", type=str, default="./pickle/model.pkl")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    _, summary, _ = train_and_save(args.data_dir, args.model_out, args.random_state)
    print("Training complete.")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
