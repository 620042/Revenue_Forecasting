#!/usr/bin/env bash
set -euo pipefail

# 1. Accept arguments from the pipeline, or fall back to defaults for local runs
DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

# 2. Make sure the output folder exists before writing to it
mkdir -p "$(dirname "$OUTPUT_PATH")"

echo "Starting feature generation..."
# 3. Run feature generation
python src/generate_features.py --data-dir "$DATA_DIR" --out features.csv

echo "Running model predictions..."
# 4. Run the prediction script
python src/predict.py --features features.csv --model "$MODEL_PATH" --output "$OUTPUT_PATH"

echo "Pipeline executed end-to-end successfully!"