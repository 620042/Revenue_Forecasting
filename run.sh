#!/usr/bin/env bash
set -euo pipefail

# ./run.sh [DATA_DIR] [MODEL_PATH] [OUTPUT_PATH]
# fully offline

DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

if command -v python >/dev/null 2>&1; then
  PYTHON=python
elif command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
else
  echo "Error: python/python3 not found on PATH" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_PATH")"

echo "features..."
"$PYTHON" src/generate_features.py --data-dir "$DATA_DIR" --out features.csv

echo "predict..."
"$PYTHON" src/predict.py \
  --features features.csv \
  --data-dir "$DATA_DIR" \
  --model "$MODEL_PATH" \
  --output "$OUTPUT_PATH"

echo "insights..."
REPORT_PATH="$(dirname "$OUTPUT_PATH")/ai_summary.md"
"$PYTHON" src/generate_insights.py --predictions "$OUTPUT_PATH" --output-report "$REPORT_PATH"

echo "done -> $OUTPUT_PATH"
