set -euo pipefail
DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

mkdir -p "$(dirname "$OUTPUT_PATH")"

echo "Starting feature generation..."
python src/generate_features.py --data-dir "$DATA_DIR" --out features.csv

echo "Running model predictions..."
python src/predict.py --features features.csv --model "$MODEL_PATH" --output "$OUTPUT_PATH"

echo "Running AI Causal Inference layer..."
REPORT_PATH="$(dirname "$OUTPUT_PATH")/ai_summary.md"
python src/generate_insights.py --predictions "$OUTPUT_PATH" --output-report "$REPORT_PATH"
# ==========================================

echo "Pipeline executed end-to-end successfully!"