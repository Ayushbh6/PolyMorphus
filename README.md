# Polymarket Favorite Bias Research

## Hypothesis
In betting markets, there is a "long-term favorite bias" where betting on high probability events (90%+) has an edge due to demand for "lottery tickets" from gamblers, which creates underpriced opportunities for favorites.

## Research Plan
1. **Data Collection**: Use Polymarket API to get historical market data
2. **Filtering**: Focus on high probability events (90%+ implied probability)
3. **Comparison**: Compare implied probability to realized outcomes
4. **Analysis**: Determine if there's a statistically significant bias
5. **Modeling**: If bias found, develop prediction model

## Project Structure
- `src/api_client.py` - Polymarket API wrapper
- `src/analysis.py` - Statistical analysis functions
- `data/` - Raw and processed market data
- `analysis/` - Jupyter notebooks for EDA and visualization

## Setup
1. Create and activate your virtual environment
2. Install dependencies from `requirements.txt`
3. (Optional) Create `.env` from `.env.example` for custom API base URLs

## Daily Workflow (19:00 Europe/Paris)
Run these two commands each day:

1. Capture snapshot (writes parquet by default)

```powershell
C:/myPython/Polymarket/venv/Scripts/python.exe -m src.daily_snapshot --timezone Europe/Paris
```

2. Extract strategy candidates (`>=90%` implied probability and `<=30` days to resolution)

```powershell
C:/myPython/Polymarket/venv/Scripts/python.exe -m src.extract_candidates --threshold 0.90 --max-days 30
```

## Main Output Files
- `data/snapshots/snapshot_YYYYMMDD_HHMM_Europe-Paris.parquet`
- `data/signals/candidates_90pct_30d.parquet`
- `data/signals/candidates_90pct_30d_first_hit.parquet`

To also write CSV versions, add `--write-csv` to either command.

## Data Included in the Candidate Table
The candidates table is a single denormalized dataset (no join required) and includes:
- Market identity: IDs, slug, category, subcategory, ticker
- Market text: question, description, resolution source
- Outcome info: outcome label, implied probability, token ID
- Timing: snapshot timestamp and days-to-resolution
- Liquidity/price microstructure: best bid/ask, spread, volume/liquidity windows
- Risk/structure flags: neg risk, order book settings, fee/reward flags
- Lifecycle/event metadata: approval/restriction flags, created/updated timestamps, event details

## Key Metrics
- **Calibration**: How well do implied probabilities match realized outcomes?
- **Brier Score**: Mean squared error of probability predictions
- **Edge**: (Realized Probability - Implied Probability)
