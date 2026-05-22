# Enterprise Fintech Governance Intelligence Platform

A professional Streamlit dashboard for finance operations, audit analytics, and AI-driven expense governance.

## Features
- **Overview** — KPIs, monthly spend trend, governance maturity, category breakdown
- **Vendor Analytics** — Top vendor spend + transaction count charts
- **Department Analytics** — Spend by department, quarterly heatmap
- **Duplicate Analysis** — Flagged transaction distribution
- **Flagged Transactions** — Risk breakdown by category
- **AI Classification Insights** — Treemap, RegDex distribution, fraud heatmap
- **AI Analyst Chatbot** — Claude-powered analyst aware of your live data
- **Exports** — Download cleaned CSV, flagged CSV, quality report JSON

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
streamlit run app.py
```

## Data Inputs (upload via sidebar)
| File | Required |
|------|----------|
| `cleaned_expenses.csv` | ✅ Yes |
| `flagged_transactions.csv` | Optional |
| `quality_report.json` | Optional |
