"""
Offline summary report from predictions.
No API calls — just fills a markdown template with the forecast numbers.
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _load_aggregate(predictions_path: str) -> pd.DataFrame | None:
    out_dir = os.path.dirname(predictions_path) or "."
    for name in ("horizon_forecasts.csv", "predictions_aggregate.csv"):
        agg_path = os.path.join(out_dir, name)
        if os.path.exists(agg_path):
            return pd.read_csv(agg_path)
    return None


def _blended_horizons(agg: pd.DataFrame | None, daily: pd.DataFrame) -> pd.DataFrame:
    if agg is not None and not agg.empty:
        blended = agg[agg["level"] == "blended"].copy()
        if not blended.empty:
            return blended
    rows = []
    for h in (30, 60, 90):
        w = daily.tail(h)
        spend = float(w["spend"].sum())
        r_lo = float(w["predicted_revenue_lower"].sum())
        r_md = float(w["predicted_revenue_median"].sum())
        r_hi = float(w["predicted_revenue_upper"].sum())
        rows.append(
            {
                "horizon_days": h,
                "spend_planned": spend,
                "revenue_p10": r_lo,
                "revenue_p50": r_md,
                "revenue_p90": r_hi,
                "roas_p10": r_lo / spend if spend else 0,
                "roas_p50": r_md / spend if spend else 0,
                "roas_p90": r_hi / spend if spend else 0,
            }
        )
    return pd.DataFrame(rows)


def _anomaly_notes(daily: pd.DataFrame) -> list[str]:
    notes = []
    d = daily.copy()
    d["width"] = d["predicted_revenue_upper"] - d["predicted_revenue_lower"]
    d["roas_med"] = np.where(
        d["spend"] > 0, d["predicted_revenue_median"] / d["spend"], np.nan
    )

    wide = d.nlargest(3, "width")
    for _, row in wide.iterrows():
        notes.append(
            f"- wide interval on {pd.to_datetime(row['date']).date()} "
            f"(width ~${row['width']:,.0f}, spend ${row['spend']:,.0f})"
        )

    if d["roas_med"].notna().sum() > 10:
        recent = d.tail(28)
        prior = d.iloc[-56:-28] if len(d) >= 56 else d.head(max(len(d) // 2, 1))
        r_recent = float(recent["predicted_revenue_median"].sum() / max(recent["spend"].sum(), 1))
        r_prior = float(prior["predicted_revenue_median"].sum() / max(prior["spend"].sum(), 1))
        spend_delta = float(recent["spend"].sum() / max(prior["spend"].sum(), 1) - 1.0)
        if spend_delta > 0.15 and r_recent < r_prior * 0.9:
            notes.append(
                f"- last 28d spend up {spend_delta:.0%} vs prior window but roas went "
                f"{r_prior:.2f}x -> {r_recent:.2f}x (maybe saturation)"
            )
        elif r_recent > r_prior * 1.1:
            notes.append(
                f"- roas improved lately: {r_prior:.2f}x -> {r_recent:.2f}x (last 28d)"
            )

    if not notes:
        notes.append("- nothing crazy stood out in the intervals")
    return notes


def _channel_notes(agg: pd.DataFrame | None) -> list[str]:
    if agg is None or agg.empty:
        return ["- no channel breakdown for this run"]
    ch = agg[(agg["level"] == "channel") & (agg["horizon_days"] == 30)].copy()
    if ch.empty:
        return ["- no channel breakdown for this run"]
    ch = ch.sort_values("spend_planned", ascending=False)
    notes = []
    total_spend = ch["spend_planned"].sum()
    for _, row in ch.iterrows():
        share = row["spend_planned"] / total_spend if total_spend else 0
        notes.append(
            f"- {row['channel']}: spend ${row['spend_planned']:,.0f} ({share:.0%}), "
            f"median roas {row['roas_p50']:.2f}x "
            f"({row['roas_p10']:.2f}x - {row['roas_p90']:.2f}x)"
        )
    top = ch.iloc[0]
    if total_spend and top["spend_planned"] / total_spend > 0.7:
        notes.append(
            f"- most budget is on {top['channel']} "
            f"({top['spend_planned']/total_spend:.0%}) - watch if cpa goes up"
        )
    return notes


def build_report(daily: pd.DataFrame, agg: pd.DataFrame | None) -> str:
    blended = _blended_horizons(agg, daily)
    h30 = blended[blended["horizon_days"] == 30].iloc[0]
    h60 = blended[blended["horizon_days"] == 60].iloc[0]
    h90 = blended[blended["horizon_days"] == 90].iloc[0]

    anomalies = "\n".join(_anomaly_notes(daily))
    channels = "\n".join(_channel_notes(agg))

    spread_90 = h90["revenue_p90"] - h90["revenue_p10"]
    mid_roas = h30["roas_p50"]

    if mid_roas >= 5:
        outlook = (
            "roas looks strong on paper. still worth checking incrementality "
            "(brand search / remarketing often take credit for organic)."
        )
    elif mid_roas >= 2.5:
        outlook = (
            "roas looks okay for planning. use p10 as a safer floor for budget / inventory."
        )
    else:
        outlook = (
            "roas is weak. cut weak prospecting, keep search/brand, recheck creatives."
        )

    risks = []
    if spread_90 / max(h90["revenue_p50"], 1) > 1.5:
        risks.append(
            "90d range is pretty wide vs the median - check weekly and update after ~2 weeks of new data."
        )
    risks.append(
        "meta revenue is estimated (no purchase revenue in the csv). treat meta numbers as approximate."
    )
    risks.append(
        "we use platform attribution as-is, so google/bing/meta can overlap on the same sales."
    )
    if mid_roas < 2.0:
        risks.append(
            "if weekly roas stays under p10 for 2 weeks, cut non-brand prospecting ~20%."
        )
    else:
        risks.append(
            f"simple rule: if weekly roas drops under 30d p10 ({h30['roas_p10']:.2f}x), "
            "trim prospecting 15-25% until it recovers."
        )

    risk_md = "\n".join(f"- {r}" for r in risks)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return f"""# Forecast summary

_generated {ts} (offline, no api)_

## summary

p10 / p50 / p90 under the current spend plan:

| days | spend | rev p10 | rev p50 | rev p90 | roas p10 | roas p50 | roas p90 |
|-----:|------:|--------:|--------:|--------:|---------:|---------:|---------:|
| 30 | ${h30['spend_planned']:,.2f} | ${h30['revenue_p10']:,.2f} | ${h30['revenue_p50']:,.2f} | ${h30['revenue_p90']:,.2f} | {h30['roas_p10']:.2f}x | {h30['roas_p50']:.2f}x | {h30['roas_p90']:.2f}x |
| 60 | ${h60['spend_planned']:,.2f} | ${h60['revenue_p10']:,.2f} | ${h60['revenue_p50']:,.2f} | ${h60['revenue_p90']:,.2f} | {h60['roas_p10']:.2f}x | {h60['roas_p50']:.2f}x | {h60['roas_p90']:.2f}x |
| 90 | ${h90['spend_planned']:,.2f} | ${h90['revenue_p10']:,.2f} | ${h90['revenue_p50']:,.2f} | ${h90['revenue_p90']:,.2f} | {h90['roas_p10']:.2f}x | {h90['roas_p50']:.2f}x | {h90['roas_p90']:.2f}x |

30d median roas ~ **{mid_roas:.2f}x**. {outlook}

## variance / weird days

p90 - p10 on 90d revenue ~ **${spread_90:,.0f}**.

why the range moves:
- seasonality (month / dow)
- channel mix + recent 7d/28d roas
- spend is nonlinear in the model (log/sqrt) so scaling budget changes marginal return

signals:
{anomalies}

## channels (30d)

{channels}

## risks / notes

{risk_md}

## method (short)

- quantile HGBR on log1p(revenue), then roas = revenue / spend
- horizons = last 30/60/90 days under this spend plan
- report is fully offline
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, default="./output/predictions.csv")
    parser.add_argument("--output-report", type=str, default="./output/ai_summary.md")
    args = parser.parse_args()

    if not os.path.exists(args.predictions):
        raise SystemExit(f"Error: {args.predictions} not found. Run predict first.")

    daily = pd.read_csv(args.predictions)
    if "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"])
    agg = _load_aggregate(args.predictions)
    report = build_report(daily, agg)

    os.makedirs(os.path.dirname(args.output_report) or ".", exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Wrote {args.output_report}")


if __name__ == "__main__":
    main()
