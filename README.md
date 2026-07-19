# Revenue Forecasting

Forecast revenue + ROAS from Google / Bing / Meta ads data. Outputs probabilistic ranges (p10, p50, p90).

Python 3.11+

## Run

```bash
pip install -r requirements.txt
bash run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

Works offline. No API key needed.

## Pipeline

`run.sh` does:

1. `generate_features.py` → `features.csv`
2. `predict.py` + `pickle/model.pkl` → `output/predictions.csv`
3. `generate_insights.py` → `output/ai_summary.md`

Also writes `output/horizon_forecasts.csv` (30/60/90 day totals by channel etc).

Main file for scoring is **`output/predictions.csv`**.

### Try a different budget

```bash
python src/predict.py --features features.csv --data-dir ./data --model ./pickle/model.pkl --output ./output/predictions.csv --budget-multiplier 1.2
```

## Model notes

- 3 quantile HGBR models (0.1 / 0.5 / 0.9), target = log1p(revenue)
- features: spend, log/sqrt spend, clicks, imps, ctr, cpc, month/dow, rolling roas
- Meta has no revenue column in the csv, so we estimate it as spend * proxy ROAS by campaign type (conversion*AOV was wrong and blew up ROAS)
- to retrain: open `notebooks/train_and_eval.ipynb` or run `python src/train_model.py`

## Folder layout

```
run.sh
requirements.txt
README.md
data/
pickle/model.pkl
src/
notebooks/train_and_eval.ipynb
output/
```
