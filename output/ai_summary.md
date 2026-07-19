# Forecast summary

_generated 2026-07-19 13:01 UTC (offline, no api)_

## summary

p10 / p50 / p90 under the current spend plan:

| days | spend | rev p10 | rev p50 | rev p90 | roas p10 | roas p50 | roas p90 |
|-----:|------:|--------:|--------:|--------:|---------:|---------:|---------:|
| 30 | $68,260.16 | $267,502.80 | $331,362.69 | $439,737.58 | 3.92x | 4.85x | 6.44x |
| 60 | $136,440.48 | $515,610.40 | $672,313.45 | $873,323.78 | 3.78x | 4.93x | 6.40x |
| 90 | $184,884.47 | $726,963.65 | $973,266.84 | $1,281,451.37 | 3.93x | 5.26x | 6.93x |

30d median roas ~ **4.85x**. roas looks okay for planning. use p10 as a safer floor for budget / inventory.

## variance / weird days

p90 - p10 on 90d revenue ~ **$554,488**.

why the range moves:
- seasonality (month / dow)
- channel mix + recent 7d/28d roas
- spend is nonlinear in the model (log/sqrt) so scaling budget changes marginal return

signals:
- wide interval on 2025-12-03 (width ~$105,999, spend $10,327)
- wide interval on 2025-12-01 (width ~$92,376, spend $62,337)
- wide interval on 2024-11-29 (width ~$91,017, spend $39,987)

## channels (30d)

- Google: spend $58,225 (83%), median roas 3.72x (2.85x - 5.74x)
- Meta: spend $8,234 (12%), median roas 6.32x (3.81x - 13.53x)
- Bing: spend $3,704 (5%), median roas 15.98x (4.12x - 25.67x)
- most budget is on Google (83%) - watch if cpa goes up

## risks / notes

- meta revenue is estimated (no purchase revenue in the csv). treat meta numbers as approximate.
- we use platform attribution as-is, so google/bing/meta can overlap on the same sales.
- simple rule: if weekly roas drops under 30d p10 (3.92x), trim prospecting 15-25% until it recovers.

## method (short)

- quantile HGBR on log1p(revenue), then roas = revenue / spend
- horizons = last 30/60/90 days under this spend plan
- report is fully offline
