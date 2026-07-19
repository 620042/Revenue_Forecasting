import os
import argparse
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--out', type=str, default='features.csv')
    args = parser.parse_args()

    bing_df = pd.read_csv(os.path.join(args.data_dir, 'bing_campaign_stats.csv'))
    google_df = pd.read_csv(os.path.join(args.data_dir, 'google_ads_campaign_stats.csv'))
    meta_df = pd.read_csv(os.path.join(args.data_dir, 'meta_ads_campaign_stats.csv'))

    bing_std = pd.DataFrame({
        'date': pd.to_datetime(bing_df['TimePeriod']),
        'spend': bing_df['Spend'].fillna(0),
        'conversions': bing_df['Conversions'].fillna(0),
        'revenue': bing_df['Revenue'].fillna(0)
    })

    google_std = pd.DataFrame({
        'date': pd.to_datetime(google_df['segments_date']),
        'spend': google_df['metrics_cost_micros'].fillna(0) / 1_000_000,
        'conversions': google_df['metrics_conversions'].fillna(0),
        'revenue': google_df['metrics_conversions_value'].fillna(0)
    })

    total_rev_known = bing_std['revenue'].sum() + google_std['revenue'].sum()
    total_conv_known = bing_std['conversions'].sum() + google_std['conversions'].sum()
    blended_aov = total_rev_known / max(total_conv_known, 1)

    meta_std = pd.DataFrame({
        'date': pd.to_datetime(meta_df['date_start']),
        'spend': meta_df['spend'].fillna(0),
        'conversions': meta_df['conversion'].fillna(0),
        'revenue': meta_df['conversion'].fillna(0) * blended_aov
    })

    combined = pd.concat([bing_std, google_std, meta_std], ignore_index=True)
    combined['month'] = combined['date'].dt.month
    combined['day_of_week'] = combined['date'].dt.dayofweek
    
    features = combined.groupby(['date', 'month', 'day_of_week']).agg({
        'spend': 'sum',
        'revenue': 'sum'
    }).reset_index()

    features.to_csv(args.out, index=False)
    print(f"Success: Features saved to {args.out}")

if __name__ == '__main__':
    main()