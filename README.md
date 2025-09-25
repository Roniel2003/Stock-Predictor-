# 30-Day Stock Predictor (Regimes + Jump-Diffusion + Monte Carlo)

This script forecasts the next 30 trading days for any list of symbols using:

- K-means regime clustering on returns/volatility
- Markov regime transitions
- Jump-Diffusion Monte Carlo

It produces per-day forecast tables and 30-day summary probabilities for each symbol.

## Requirements

- Python 3.9+
- `numpy`, `pandas`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Synthetic Demo (no data required):
```bash
python stock_30d_predictor.py
```

### 2. Download Real Data Automatically:
```bash
python stock_30d_predictor.py --download_data --symbols AAPL MSFT SPY --start 2022-01-01
```

### 3. Use Existing CSV Files from Data Directory:
```bash
python stock_30d_predictor.py --use_real_data --symbols AAPL MSFT SPY --data_dir ./data
```

### 4. Load Custom CSV Files (NEW!):
```bash
# Using filename as symbol
python stock_30d_predictor.py --csv_files /path/to/AAPL.csv /path/to/MSFT.csv

# Specifying custom symbol names
python stock_30d_predictor.py --csv_files APPLE:/path/to/apple_data.csv MICROSOFT:/path/to/msft_data.csv

# Mixed format
python stock_30d_predictor.py --csv_files AAPL.csv CUSTOM:/path/to/other_stock.csv
```

### Optional Arguments:
- `--start YYYY-MM-DD` to restrict history window start
- `--end YYYY-MM-DD` to restrict history window end
- `--horizon INT` forecast horizon in trading days (default 30)
- `--sims INT` number of Monte Carlo paths (default 10000)

## Outputs

Artifacts are written to `artifacts/`:

- `<SYMBOL>_forecast_30d.csv`: Day 0..H table (mean, median, p10/p25/p75/p90, expected return from t0)
- `<SYMBOL>_summary.json`: Probabilities of hitting +5%/−5% within 30 days, terminal distribution stats, jump/regime params
- `portfolio_suggestion.json`: Simple long-only weights by expected 30-day return

## Notes

- Works offline using synthetic demo mode.
- For real data, ensure your CSVs have clean `Date` and price columns.
