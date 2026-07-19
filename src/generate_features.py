"""Build features from bing/google/meta csvs.

Meta has no revenue col — we use spend * proxy_roas by campaign type
(conversion * AOV inflated everything, don't use that).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

# default proxy roas for meta campaign types (refined from bing/google when possible)
META_TYPE_PROXY_ROAS = {
    "Remarketing": 5.5,
    "Prospecting": 3.0,
    "Brand": 6.0,
    "Generic": 3.5,
    "Other": 3.5,
}
PROXY_ROAS_MIN = 1.5
PROXY_ROAS_MAX = 8.0


def _find_csv(data_dir: str, patterns: list[str]) -> str:
    """Find first matching CSV by filename pattern (case-insensitive)."""
    all_csvs = glob.glob(os.path.join(data_dir, "*.csv"))
    lower_map = {os.path.basename(p).lower(): p for p in all_csvs}
    for pattern in patterns:
        for name, path in lower_map.items():
            if pattern in name:
                return path
    raise FileNotFoundError(
        f"No CSV matching {patterns} under {data_dir}. Found: {list(lower_map)}"
    )


def _infer_meta_campaign_type(name: str) -> str:
    n = str(name).lower()
    if "remarketing" in n or "retarget" in n:
        return "Remarketing"
    if "prospect" in n:
        return "Prospecting"
    if "brand" in n:
        return "Brand"
    if "generic" in n:
        return "Generic"
    return "Other"


def _normalize_google_type(raw: str) -> str:
    mapping = {
        "SEARCH": "Search",
        "PERFORMANCE_MAX": "PerformanceMax",
        "SHOPPING": "Shopping",
        "DISPLAY": "Display",
        "VIDEO": "Video",
        "DEMAND_GEN": "DemandGen",
    }
    return mapping.get(str(raw).upper(), str(raw).title() if pd.notna(raw) else "Other")


def _normalize_bing_type(raw: str) -> str:
    if pd.isna(raw):
        return "Other"
    return str(raw).replace(" ", "")


def _calibrate_proxy_from_known(bing: pd.DataFrame, google: pd.DataFrame) -> dict:
    """Refine Meta proxy ROAS using observed Bing/Google type ROAS when available."""
    known = pd.concat([bing, google], ignore_index=True)
    proxies = dict(META_TYPE_PROXY_ROAS)
    type_roas = (
        known.groupby("campaign_type")
        .agg(spend=("spend", "sum"), revenue=("revenue", "sum"))
        .reset_index()
    )
    type_roas["roas"] = type_roas["revenue"] / type_roas["spend"].clip(lower=1e-9)

    # Map Meta types → closest paid analogues
    analogue = {
        "Remarketing": ["Search"],
        "Prospecting": ["PerformanceMax", "DemandGen", "Display"],
        "Brand": ["Search"],
        "Generic": ["Search", "Shopping"],
        "Other": ["PerformanceMax", "Search"],
    }
    for meta_type, candidates in analogue.items():
        rows = type_roas[type_roas["campaign_type"].isin(candidates)]
        if len(rows) and rows["spend"].sum() > 0:
            r = float(rows["revenue"].sum() / max(rows["spend"].sum(), 1e-9))
            proxies[meta_type] = float(np.clip(r, PROXY_ROAS_MIN, PROXY_ROAS_MAX))
    return proxies


def load_standardized(data_dir: str) -> pd.DataFrame:
    bing_path = _find_csv(data_dir, ["bing"])
    google_path = _find_csv(data_dir, ["google"])
    meta_path = _find_csv(data_dir, ["meta"])

    bing_raw = pd.read_csv(bing_path)
    google_raw = pd.read_csv(google_path)
    meta_raw = pd.read_csv(meta_path)

    bing = pd.DataFrame(
        {
            "date": pd.to_datetime(bing_raw["TimePeriod"], errors="coerce"),
            "channel": "Bing",
            "campaign_id": bing_raw["CampaignId"].astype(str),
            "campaign_name": bing_raw["CampaignName"].astype(str),
            "campaign_type": bing_raw["CampaignType"].map(_normalize_bing_type),
            "spend": pd.to_numeric(bing_raw["Spend"], errors="coerce").fillna(0).clip(lower=0),
            "clicks": pd.to_numeric(bing_raw["Clicks"], errors="coerce").fillna(0).clip(lower=0),
            "impressions": pd.to_numeric(bing_raw["Impressions"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "conversions": pd.to_numeric(bing_raw["Conversions"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "revenue": pd.to_numeric(bing_raw["Revenue"], errors="coerce").fillna(0).clip(lower=0),
            "daily_budget": pd.to_numeric(bing_raw.get("DailyBudget", 0), errors="coerce").fillna(0),
        }
    )

    google = pd.DataFrame(
        {
            "date": pd.to_datetime(google_raw["segments_date"], errors="coerce"),
            "channel": "Google",
            "campaign_id": google_raw["campaign_id"].astype(str),
            "campaign_name": google_raw["campaign_name"].astype(str),
            "campaign_type": google_raw["campaign_advertising_channel_type"].map(
                _normalize_google_type
            ),
            "spend": (
                pd.to_numeric(google_raw["metrics_cost_micros"], errors="coerce").fillna(0) / 1_000_000
            ).clip(lower=0),
            "clicks": pd.to_numeric(google_raw["metrics_clicks"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "impressions": pd.to_numeric(google_raw["metrics_impressions"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "conversions": pd.to_numeric(google_raw["metrics_conversions"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "revenue": pd.to_numeric(google_raw["metrics_conversions_value"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "daily_budget": pd.to_numeric(
                google_raw.get("campaign_budget_amount", 0), errors="coerce"
            ).fillna(0),
        }
    )

    proxies = _calibrate_proxy_from_known(bing, google)
    meta_types = meta_raw["campaign_name"].map(_infer_meta_campaign_type)
    meta_spend = pd.to_numeric(meta_raw["spend"], errors="coerce").fillna(0).clip(lower=0)
    meta_proxy = meta_types.map(proxies).astype(float)
    meta_revenue = (meta_spend * meta_proxy).clip(lower=0)

    meta = pd.DataFrame(
        {
            "date": pd.to_datetime(meta_raw["date_start"], errors="coerce"),
            "channel": "Meta",
            "campaign_id": meta_raw["campaign_id"].astype(str),
            "campaign_name": meta_raw["campaign_name"].astype(str),
            "campaign_type": meta_types,
            "spend": meta_spend,
            "clicks": pd.to_numeric(meta_raw["clicks"], errors="coerce").fillna(0).clip(lower=0),
            "impressions": pd.to_numeric(meta_raw["impressions"], errors="coerce")
            .fillna(0)
            .clip(lower=0),
            "conversions": 0.0,  # Meta conversion field is event-like, not purchases
            "revenue": meta_revenue,
            "daily_budget": pd.to_numeric(meta_raw.get("daily_budget", 0), errors="coerce").fillna(
                0
            ),
        }
    )

    combined = pd.concat([bing, google, meta], ignore_index=True)
    combined = combined.dropna(subset=["date"])
    combined = combined.sort_values(["date", "channel", "campaign_id"]).reset_index(drop=True)

    # Soft validation warnings (do not fail the run)
    if (combined["spend"] < 0).any():
        warnings.warn("Negative spend rows detected and clipped.", stacklevel=2)
    n_dup = combined.duplicated(subset=["date", "channel", "campaign_id"]).sum()
    if n_dup:
        warnings.warn(f"{n_dup} duplicate campaign-day rows; aggregating.", stacklevel=2)
        combined = (
            combined.groupby(
                ["date", "channel", "campaign_id", "campaign_name", "campaign_type"],
                as_index=False,
            )
            .agg(
                {
                    "spend": "sum",
                    "clicks": "sum",
                    "impressions": "sum",
                    "conversions": "sum",
                    "revenue": "sum",
                    "daily_budget": "max",
                }
            )
        )

    return combined


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month"] = out["date"].dt.month
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int)
    out["day_of_week"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["log_spend"] = np.log1p(out["spend"])
    out["sqrt_spend"] = np.sqrt(out["spend"].clip(lower=0))
    out["ctr"] = np.where(out["impressions"] > 0, out["clicks"] / out["impressions"], 0.0)
    out["cpc"] = np.where(out["clicks"] > 0, out["spend"] / out["clicks"], 0.0)
    out["budget_utilization"] = np.where(
        out["daily_budget"] > 0, out["spend"] / out["daily_budget"], 0.0
    )
    out["roas"] = np.where(out["spend"] > 0, out["revenue"] / out["spend"], 0.0)

    # Channel-level rolling history (no leakage: shift by 1 day within channel)
    out = out.sort_values(["channel", "date", "campaign_id"]).reset_index(drop=True)
    daily_channel = (
        out.groupby(["channel", "date"], as_index=False)
        .agg(ch_spend=("spend", "sum"), ch_revenue=("revenue", "sum"))
        .sort_values(["channel", "date"])
    )
    for window in (7, 28):
        daily_channel[f"ch_spend_{window}d"] = (
            daily_channel.groupby("channel")["ch_spend"]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
            .fillna(0)
        )
        daily_channel[f"ch_revenue_{window}d"] = (
            daily_channel.groupby("channel")["ch_revenue"]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
            .fillna(0)
        )
        daily_channel[f"ch_roas_{window}d"] = np.where(
            daily_channel[f"ch_spend_{window}d"] > 0,
            daily_channel[f"ch_revenue_{window}d"] / daily_channel[f"ch_spend_{window}d"],
            0.0,
        )

    out = out.merge(
        daily_channel.drop(columns=["ch_spend", "ch_revenue"]),
        on=["channel", "date"],
        how="left",
    )
    roll_cols = [
        c
        for c in out.columns
        if re.match(r"ch_(spend|revenue|roas)_\d+d", c)
    ]
    out[roll_cols] = out[roll_cols].fillna(0)
    return out


def build_daily_blended(campaign_df: pd.DataFrame) -> pd.DataFrame:
    """Daily blended panel used as the primary scoring feature/prediction grain."""
    daily = (
        campaign_df.groupby(["date", "month", "day_of_week", "weekofyear", "is_weekend"], as_index=False)
        .agg(
            spend=("spend", "sum"),
            revenue=("revenue", "sum"),
            clicks=("clicks", "sum"),
            impressions=("impressions", "sum"),
            log_spend=("log_spend", "sum"),
            sqrt_spend=("spend", lambda s: np.sqrt(s.sum())),
            ch_spend_7d=("ch_spend_7d", "sum"),
            ch_revenue_7d=("ch_revenue_7d", "sum"),
            ch_spend_28d=("ch_spend_28d", "sum"),
            ch_revenue_28d=("ch_revenue_28d", "sum"),
        )
    )
    daily["log_spend"] = np.log1p(daily["spend"])
    daily["sqrt_spend"] = np.sqrt(daily["spend"].clip(lower=0))
    daily["ctr"] = np.where(daily["impressions"] > 0, daily["clicks"] / daily["impressions"], 0.0)
    daily["cpc"] = np.where(daily["clicks"] > 0, daily["spend"] / daily["clicks"], 0.0)
    daily["ch_roas_7d"] = np.where(
        daily["ch_spend_7d"] > 0, daily["ch_revenue_7d"] / daily["ch_spend_7d"], 0.0
    )
    daily["ch_roas_28d"] = np.where(
        daily["ch_spend_28d"] > 0, daily["ch_revenue_28d"] / daily["ch_spend_28d"], 0.0
    )
    daily["roas"] = np.where(daily["spend"] > 0, daily["revenue"] / daily["spend"], 0.0)
    return daily.sort_values("date").reset_index(drop=True)


def build_features(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_standardized(data_dir)
    campaign = add_engineered_features(raw)
    daily = build_daily_blended(campaign)
    return daily, campaign


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out", type=str, default="features.csv")
    args = parser.parse_args()

    daily, _campaign = build_features(args.data_dir)
    daily.to_csv(args.out, index=False)
    print(f"Success: Features saved to {args.out} ({len(daily)} daily rows)")


if __name__ == "__main__":
    main()
