# src/generate_insights.py
import os
import json
import argparse
import urllib.request
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=str, default='./output/predictions.csv')
    parser.add_argument('--output-report', type=str, default='./output/ai_summary.md')
    args = parser.parse_args()

    if not os.path.exists(args.predictions):
        print(f"Error: {args.predictions} not found! Please run your forecast pipeline first.")
        return

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not found.")
        return

    df = pd.read_csv(args.predictions)
    total_spend = df['spend'].sum()
    predicted_rev_lower = df['predicted_revenue_lower'].sum()
    predicted_rev_median = df['predicted_revenue_median'].sum()
    predicted_rev_upper = df['predicted_revenue_upper'].sum()

    roas_lower = predicted_rev_lower / max(total_spend, 1)
    roas_median = predicted_rev_median / max(total_spend, 1)
    roas_upper = predicted_rev_upper / max(total_spend, 1)

    prompt = f"""
    You are an expert E-commerce Growth Strategist and Media Mix Modeling Analyst. 
    Analyze the following forecasted digital marketing performance metrics for the upcoming aggregate planning period:

    --- FORWARD-LOOKING METRICS SUMMARY ---
    - Total Media Budget Planned: ${total_spend:,.2f}
    - Probabilistic Revenue Forecast:
      * Lower Bound: ${predicted_rev_lower:,.2f}
      * Median Target: ${predicted_rev_median:,.2f}
      * Upper Bound: ${predicted_rev_upper:,.2f}
    - Blended ROAS Projections:
      * Conservative ROAS: {roas_lower:.2f}x
      * Expected Median ROAS: {roas_median:.2f}x
      * Optimistic ROAS: {roas_upper:.2f}x
    ---------------------------------------

    Please provide a concise executive-ready business intelligence report structured exactly as follows:
    1. **Executive Summary**: Interpret the expected median revenue and explain the performance outlook.
    2. **Variance Analysis**: Break down what factors could explain the spread between the Conservative and Optimistic revenue boundaries.
    3. **Operational Risk Assessment**: Flag specific budget inefficiencies and actionable adjustments to hedge downside risk.
    """

    print("Generating AI-assisted causal insights using direct REST API...")
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key={api_key}"
    headers = {'Content-Type': 'application/json'}
    data = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}]
    }).encode('utf-8')

    req = urllib.request.Request(url, data=data, headers=headers)
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            generated_text = result['candidates'][0]['content']['parts'][0]['text']
            
        with open(args.output_report, 'w', encoding='utf-8') as f:
            f.write(generated_text)
            
        print(f"Success: AI Causal Insights written to {args.output_report}")
        
    except urllib.error.HTTPError as e:
        error_info = e.read().decode('utf-8')
        print(f"HTTP Error: {e.code} - {error_info}")
    except Exception as e:
        print(f"Failed to call API: {e}")

if __name__ == '__main__':
    main()