"""Quantile HGBR forecaster (p10/p50/p90) + budget / horizon helpers."""
from __future__ import annotations

import argparse
import os
import pickle
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURE_COLUMNS = [
    "spend",
    "log_spend",
    "sqrt_spend",
    "clicks",
    "impressions",
    "ctr",
    "cpc",
    "month",
    "weekofyear",
    "day_of_week",
    "is_weekend",
    "ch_spend_7d",
    "ch_roas_7d",
    "ch_spend_28d",
    "ch_roas_28d",
]

HORIZONS = (30, 60, 90)


class ProbabilisticForecaster:
    """3 quantile models on log1p(revenue)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_columns = list(FEATURE_COLUMNS)
        self.models = {
            "lower": HistGradientBoostingRegressor(
                loss="quantile",
                quantile=0.10,
                max_depth=6,
                learning_rate=0.08,
                max_iter=250,
                l2_regularization=0.1,
                random_state=random_state,
            ),
            "median": HistGradientBoostingRegressor(
                loss="quantile",
                quantile=0.50,
                max_depth=6,
                learning_rate=0.08,
                max_iter=250,
                l2_regularization=0.1,
                random_state=random_state,
            ),
            "upper": HistGradientBoostingRegressor(
                loss="quantile",
                quantile=0.90,
                max_depth=6,
                learning_rate=0.08,
                max_iter=250,
                l2_regularization=0.1,
                random_state=random_state,
            ),
        }

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0.0
        return X[self.feature_columns].astype(float).fillna(0.0)

    def train(self, df: pd.DataFrame, target_col: str = "revenue") -> dict:
        X = self._prepare_X(df)
        y = np.log1p(df[target_col].astype(float).clip(lower=0))
        metrics = {}
        for name, model in self.models.items():
            model.fit(X, y)
            metrics[name] = "fitted"
        return metrics

    def _ordered_quantiles(self, lower, median, upper):
        lower = np.maximum(lower, 0.0)
        median = np.maximum(median, 0.0)
        upper = np.maximum(upper, 0.0)
        # Enforce lower <= median <= upper
        stacked = np.sort(np.vstack([lower, median, upper]), axis=0)
        return stacked[0], stacked[1], stacked[2]

    def predict_range(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare_X(df)
        lower = np.expm1(self.models["lower"].predict(X))
        median = np.expm1(self.models["median"].predict(X))
        upper = np.expm1(self.models["upper"].predict(X))
        lower, median, upper = self._ordered_quantiles(lower, median, upper)
        return pd.DataFrame(
            {
                "predicted_revenue_lower": lower,
                "predicted_revenue_median": median,
                "predicted_revenue_upper": upper,
            }
        )

    def apply_budget_multiplier(self, df: pd.DataFrame, multiplier: float) -> pd.DataFrame:
        out = df.copy()
        mult = float(multiplier)
        if abs(mult - 1.0) < 1e-12:
            return out
        out["spend"] = out["spend"] * mult
        out["log_spend"] = np.log1p(out["spend"])
        out["sqrt_spend"] = np.sqrt(out["spend"].clip(lower=0))
        if "clicks" in out.columns:
            out["clicks"] = out["clicks"] * mult
        if "impressions" in out.columns:
            out["impressions"] = out["impressions"] * mult
        if "cpc" in out.columns:
            out["cpc"] = np.where(out["clicks"] > 0, out["spend"] / out["clicks"], out.get("cpc", 0))
        if "ctr" in out.columns:
            out["ctr"] = np.where(
                out["impressions"] > 0, out["clicks"] / out["impressions"], out.get("ctr", 0)
            )
        for col in ("ch_spend_7d", "ch_spend_28d"):
            if col in out.columns:
                out[col] = out[col] * mult
        return out


def _safe_roas(revenue: float, spend: float) -> float:
    return float(revenue / spend) if spend > 1e-9 else 0.0


def build_daily_predictions(
    df: pd.DataFrame, preds: pd.DataFrame
) -> pd.DataFrame:
    spend = df["spend"].astype(float).values
    out = pd.DataFrame(
        {
            "date": df["date"].values,
            "spend": spend,
            "predicted_revenue_lower": preds["predicted_revenue_lower"].values,
            "predicted_revenue_median": preds["predicted_revenue_median"].values,
            "predicted_revenue_upper": preds["predicted_revenue_upper"].values,
        }
    )
    out["predicted_roas_lower"] = np.where(
        out["spend"] > 0, out["predicted_revenue_lower"] / out["spend"], 0.0
    )
    out["predicted_roas_median"] = np.where(
        out["spend"] > 0, out["predicted_revenue_median"] / out["spend"], 0.0
    )
    out["predicted_roas_upper"] = np.where(
        out["spend"] > 0, out["predicted_revenue_upper"] / out["spend"], 0.0
    )
    return out


def aggregate_periods(
    daily_pred: pd.DataFrame,
    horizons: Iterable[int] = HORIZONS,
    level: str = "blended",
    channel: str = "ALL",
    campaign_type: str = "ALL",
    campaign_name: str = "ALL",
) -> pd.DataFrame:
    """Sum last H days as the H-day planning window (we don't get future dates at test time)."""
    df = daily_pred.sort_values("date")
    rows = []
    for h in horizons:
        window = df.tail(int(h))
        spend = float(window["spend"].sum())
        r_lo = float(window["predicted_revenue_lower"].sum())
        r_md = float(window["predicted_revenue_median"].sum())
        r_hi = float(window["predicted_revenue_upper"].sum())
        rows.append(
            {
                "horizon_days": int(h),
                "level": level,
                "channel": channel,
                "campaign_type": campaign_type,
                "campaign_name": campaign_name,
                "spend_planned": spend,
                "revenue_p10": r_lo,
                "revenue_p50": r_md,
                "revenue_p90": r_hi,
                "roas_p10": _safe_roas(r_lo, spend),
                "roas_p50": _safe_roas(r_md, spend),
                "roas_p90": _safe_roas(r_hi, spend),
            }
        )
    return pd.DataFrame(rows)


def aggregate_from_campaign(
    campaign_df: pd.DataFrame,
    forecaster: ProbabilisticForecaster,
    budget_multiplier: float,
    horizons: Iterable[int] = HORIZONS,
) -> pd.DataFrame:
    """Channel / campaign-type / campaign-level aggregates."""
    frames = []
    scaled = forecaster.apply_budget_multiplier(campaign_df, budget_multiplier)

    # Ensure engineered spend transforms exist
    scaled = scaled.copy()
    scaled["log_spend"] = np.log1p(scaled["spend"])
    scaled["sqrt_spend"] = np.sqrt(scaled["spend"].clip(lower=0))

    # Campaign level: aggregate to campaign-day then predict? Too heavy.
    # Instead group to type-day and channel-day using mean feature profile + sum spend/revenue labels.
    for level, keys in (
        ("channel", ["channel"]),
        ("campaign_type", ["channel", "campaign_type"]),
        ("campaign", ["channel", "campaign_type", "campaign_name"]),
    ):
        group_cols = keys + ["date"]
        # Build a daily panel per group with summed media metrics
        g = (
            scaled.groupby(group_cols, as_index=False)
            .agg(
                spend=("spend", "sum"),
                clicks=("clicks", "sum"),
                impressions=("impressions", "sum"),
                month=("month", "first"),
                weekofyear=("weekofyear", "first"),
                day_of_week=("day_of_week", "first"),
                is_weekend=("is_weekend", "first"),
                ch_spend_7d=("ch_spend_7d", "first"),
                ch_roas_7d=("ch_roas_7d", "first"),
                ch_spend_28d=("ch_spend_28d", "first"),
                ch_roas_28d=("ch_roas_28d", "first"),
            )
        )
        g["log_spend"] = np.log1p(g["spend"])
        g["sqrt_spend"] = np.sqrt(g["spend"].clip(lower=0))
        g["ctr"] = np.where(g["impressions"] > 0, g["clicks"] / g["impressions"], 0.0)
        g["cpc"] = np.where(g["clicks"] > 0, g["spend"] / g["clicks"], 0.0)

        preds = forecaster.predict_range(g)
        daily = build_daily_predictions(g, preds)
        # Attach keys for splitting
        for k in keys:
            daily[k] = g[k].values

        # Aggregate each group entity
        entity_cols = keys
        for entity_vals, entity_daily in daily.groupby(entity_cols):
            if not isinstance(entity_vals, tuple):
                entity_vals = (entity_vals,)
            meta = dict(zip(entity_cols, entity_vals))
            frames.append(
                aggregate_periods(
                    entity_daily,
                    horizons=horizons,
                    level=level,
                    channel=meta.get("channel", "ALL"),
                    campaign_type=meta.get("campaign_type", "ALL"),
                    campaign_name=meta.get("campaign_name", "ALL"),
                )
            )

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    # When executed as `python src/predict.py`, this module is __main__.
    # Artifacts are pickled as predict.ProbabilisticForecaster — register alias.
    import sys

    sys.modules.setdefault("predict", sys.modules[__name__])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default="features.csv")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--model", type=str, default="./pickle/model.pkl")
    parser.add_argument("--output", type=str, default="./output/predictions.csv")
    parser.add_argument("--budget-multiplier", type=float, default=1.0)
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    with open(args.model, "rb") as f:
        forecaster = pickle.load(f)

    scaled = forecaster.apply_budget_multiplier(df, args.budget_multiplier)
    preds = forecaster.predict_range(scaled)
    daily_out = build_daily_predictions(scaled, preds)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    daily_out.to_csv(args.output, index=False)
    print(f"Success: Predictions written fresh to {args.output}")

    # 30/60/90 + channel/type/campaign horizons (same output folder, distinct name)
    out_dir = os.path.dirname(args.output) or "."
    agg_path = os.path.join(out_dir, "horizon_forecasts.csv")
    level_frames = [aggregate_periods(daily_out, level="blended")]

    if args.data_dir and os.path.isdir(args.data_dir):
        from generate_features import build_features

        _daily, campaign = build_features(args.data_dir)
        level_frames.append(
            aggregate_from_campaign(campaign, forecaster, args.budget_multiplier)
        )

    aggregate = pd.concat(level_frames, ignore_index=True)
    aggregate.to_csv(agg_path, index=False)
    print(f"Success: Horizon forecasts written to {agg_path}")


if __name__ == "__main__":
    main()
