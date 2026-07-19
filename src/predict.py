# src/predict.py
import argparse
import pickle
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

class ProbabilisticForecaster:
    def __init__(self):
        self.models = {
            'lower': HistGradientBoostingRegressor(loss='quantile', quantile=0.10, random_state=42),
            'median': HistGradientBoostingRegressor(loss='quantile', quantile=0.50, random_state=42),
            'upper': HistGradientBoostingRegressor(loss='quantile', quantile=0.90, random_state=42)
        }

    def train(self, X, y):
        for q, model in self.models.items():
            model.fit(X, y)
            
    def predict_range(self, X):
        preds = {}
        for q, model in self.models.items():
            preds[q] = model.predict(X)
        return pd.DataFrame(preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', type=str, default='features.csv')
    parser.add_argument('--model', type=str, default='./pickle/model.pkl')
    parser.add_argument('--output', type=str, default='./output/predictions.csv')
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    
    with open(args.model, 'rb') as f:
        forecaster = pickle.load(f)

    X = df[['spend', 'month', 'day_of_week']]
    
    predictions = forecaster.predict_range(X)
    
    output_df = pd.DataFrame({
        'date': df['date'],
        'spend': df['spend'],
        'predicted_revenue_lower': predictions['lower'],
        'predicted_revenue_median': predictions['median'],
        'predicted_revenue_upper': predictions['upper']
    })

    # 6. Save the final predictions to the specified output path
    output_df.to_csv(args.output, index=False)
    print(f"Success: Predictions written fresh to {args.output}")

if __name__ == '__main__':
    main()