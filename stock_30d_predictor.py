# stock_30d_predictor.py
# Forecast next 30 trading days using Regimes (K-means + Markov) + Jump-Diffusion Monte Carlo
# Outputs per-day forecast tables and 30-day summary metrics per symbol
# Dependencies: numpy, pandas (matplotlib optional for charts)

import os, argparse, json
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from datetime import datetime

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

# --------------------------
# Config defaults (override via CLI)
# --------------------------
DEFAULTS = dict(
    symbols=("AAPL","MSFT","SPY"),
    data_dir="./data",
    artifacts_dir="./artifacts",
    start=None,   # e.g. "2018-01-01"
    end=None,     # e.g. "2025-09-20"
    n_regimes=3,
    kmeans_max_iter=200,
    kmeans_tol=1e-4,
    vol_lookback=21,
    jump_sigma_k=2.5,
    horizon_days=30,   # <— next 30 trading days
    n_sims=10000,
    dt=1.0,            # daily
)

# --------------------------
# Basic IO / features
# --------------------------

def ensure_dir(p): os.makedirs(p, exist_ok=True)


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = ["Date","Open","High","Low","Close","Volume"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} in {path}")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def compute_features(df: pd.DataFrame, vol_lookback: int = 21) -> pd.DataFrame:
    out = df.copy()
    out["ret"] = out["Close"].pct_change()
    out["vol"] = out["ret"].rolling(vol_lookback).std() * np.sqrt(252.0)
    out = out.dropna().reset_index(drop=True)
    return out


def download_stock_data(symbols, start_date="2020-01-01", end_date=None, data_dir="./data"):
    """Download stock data using yfinance and save as CSV files."""
    if not YFINANCE_AVAILABLE:
        raise ImportError("yfinance not available. Install with: pip install yfinance")
    
    ensure_dir(data_dir)
    
    if end_date is None:
        end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
    
    print(f"Downloading data from {start_date} to {end_date}...")
    
    for sym in symbols:
        print(f"  Fetching {sym}...")
        try:
            ticker = yf.Ticker(sym)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                print(f"  Warning: No data found for {sym}")
                continue
                
            # Convert to expected format
            df_out = pd.DataFrame({
                "Date": df.index.strftime("%Y-%m-%d"),
                "Open": df["Open"],
                "High": df["High"], 
                "Low": df["Low"],
                "Close": df["Close"],
                "Volume": df["Volume"]
            }).reset_index(drop=True)
            
            # Save to CSV
            csv_path = os.path.join(data_dir, f"{sym}.csv")
            df_out.to_csv(csv_path, index=False)
            print(f"  Saved {len(df_out)} rows to {csv_path}")
            
        except Exception as e:
            print(f"  Error downloading {sym}: {e}")
    
    print("Download complete!")


def load_symbol_csvs(data_dir: str, symbols, start=None, end=None, vol_lookback=21):
    out = {}
    for sym in symbols:
        path = os.path.join(data_dir, f"{sym}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected CSV at {path}")
        df = load_csv(path)
        if start: df = df[df["Date"] >= pd.to_datetime(start)]
        if end:   df = df[df["Date"] <= pd.to_datetime(end)]
        out[sym] = compute_features(df, vol_lookback=vol_lookback)
    return out


def load_custom_csvs(csv_files: list, start=None, end=None, vol_lookback=21):
    """Load CSV files from custom paths. Format: symbol:path or just path (uses filename as symbol)."""
    out = {}
    
    for csv_spec in csv_files:
        if ":" in csv_spec:
            # Format: SYMBOL:path/to/file.csv
            symbol, csv_path = csv_spec.split(":", 1)
        else:
            # Format: path/to/file.csv (extract symbol from filename)
            csv_path = csv_spec
            symbol = os.path.splitext(os.path.basename(csv_path))[0].upper()
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        print(f"Loading {symbol} from {csv_path}")
        df = load_csv(csv_path)
        
        if start: df = df[df["Date"] >= pd.to_datetime(start)]
        if end:   df = df[df["Date"] <= pd.to_datetime(end)]
        
        out[symbol] = compute_features(df, vol_lookback=vol_lookback)
        print(f"  Loaded {len(out[symbol])} rows for {symbol}")
    
    return out

# --------------------------
# Synthetic demo data (offline)
# --------------------------

def make_synth(symbols=("AAPL","MSFT","SPY"), n=1600, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    out = {}
    for sym in symbols:
        mu = 0.10 + 0.05*rng.random()
        sigma = 0.22 + 0.10*rng.random()
        dt = 1/252.0
        logret = (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*rng.standard_normal(n)
        px = 100*np.exp(np.cumsum(logret))
        df = pd.DataFrame({
            "Date": dates,
            "Open": px*(1+rng.normal(0,0.001,n)),
            "High": px*(1+np.abs(rng.normal(0.002,0.002,n))),
            "Low":  px*(1-np.abs(rng.normal(0.002,0.002,n))),
            "Close": px,
            "Volume": rng.integers(8_00_000, 5_000_000, n)
        })
        out[sym] = compute_features(df)
    return out

# --------------------------
# Regimes (K-means + Markov)
# --------------------------

def kmeans(X, k=3, max_iter=200, tol=1e-4, seed=42):
    X = np.asarray(X, dtype=float)
    tol = float(tol)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    if n < k:
        raise ValueError("Not enough samples for K-means.")
    idx = rng.choice(n, size=k, replace=False)
    centroids = X[idx].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(int(max_iter)):
        dists = np.linalg.norm(X[:,None,:] - centroids[None,:,:], axis=2)
        new_labels = np.argmin(dists, axis=1)
        new_centroids = np.array([X[new_labels==j].mean(axis=0) for j in range(k)])
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        labels = new_labels
        if shift < tol:
            break
    return labels, centroids


def label_regimes_by_return(labels, returns, k):
    means = [(j, np.nanmean(returns[labels==j])) for j in range(k)]
    means_sorted = sorted(means, key=lambda x: x[1])
    mapping = {means_sorted[0][0]:0, means_sorted[1][0]:1, means_sorted[2][0]:2}  # 0 bear, 1 neutral, 2 bull
    return np.array([mapping[l] for l in labels]), mapping


def estimate_markov_transition(regimes, n_states=3):
    P = np.zeros((n_states, n_states))
    for a,b in zip(regimes[:-1], regimes[1:]):
        P[a,b] += 1
    row = P.sum(axis=1, keepdims=True)
    row[row==0] = 1.0
    return P / row

# --------------------------
# Jump calibration
# --------------------------

def detect_jumps(returns, k_sigma=2.5):
    mu = np.nanmean(returns)
    sigma = np.nanstd(returns)
    if sigma == 0 or np.isnan(sigma):
        return np.zeros_like(returns, dtype=bool), mu, sigma
    z = (returns - mu) / sigma
    return (np.abs(z) > k_sigma), mu, sigma


def calibrate_jump_params(returns, dt=1.0, k_sigma=2.5, trading_days=252.0):
    jumps, mu, sigma = detect_jumps(returns, k_sigma=k_sigma)
    jump_rets = returns[jumps]
    lam = (jump_rets.size / max(1, returns.size)) / (dt/ trading_days)  # annualized intensity
    if jump_rets.size >= 2:
        mu_j = float(np.mean(jump_rets))
        sigma_j = float(np.std(jump_rets, ddof=1))
    else:
        mu_j, sigma_j = 0.0, 0.0
    return dict(lambda_=float(max(lam, 1e-8)), mu_j=mu_j, sigma_j=sigma_j, base_mu=float(mu), base_sigma=float(sigma))

# --------------------------
# Monte Carlo (GBM + Poisson jumps) + Markov regimes
# --------------------------

def simulate_paths(S0, horizon_days, n_sims, dt, regime_P, regime_params, jump_params, start_state=1, seed=123):
    rng = np.random.default_rng(seed)
    n_states = len(regime_params)
    current_state = int(start_state)

    paths = np.zeros((n_sims, horizon_days+1))
    paths[:,0] = S0

    lam = float(jump_params.get("lambda_", 0.0))
    mu_j = float(jump_params.get("mu_j", 0.0))
    sigma_j = float(jump_params.get("sigma_j", 0.0))

    for t in range(1, horizon_days+1):
        # step regime
        probs = regime_P[current_state]
        current_state = rng.choice(np.arange(n_states), p=probs)

        mu_ann = float(regime_params[current_state]["mu"])
        sig_ann = float(regime_params[current_state]["sigma"])
        mu_dt = mu_ann * (dt/252.0)
        sig_dt = sig_ann * np.sqrt(dt/252.0)

        Z = rng.standard_normal(n_sims)
        dS = (mu_dt - 0.5*sig_dt**2) + sig_dt * Z

        if lam > 0 and sigma_j >= 0:
            N = rng.poisson(lam * (dt/252.0), size=n_sims)
            J = np.where(N>0, rng.normal(mu_j, sigma_j, size=n_sims) * N, 0.0)
        else:
            J = 0.0

        paths[:,t] = paths[:,t-1] * np.exp(dS + J)

    return paths  # (n_sims, horizon+1)

# --------------------------
# Forecast helpers
# --------------------------

def per_day_summary(paths: np.ndarray) -> pd.DataFrame:
    """Return a table Day 0..H with mean/median/p10/p25/p75/p90 and daily expected return."""
    df = pd.DataFrame({
        "day": np.arange(paths.shape[1]),
        "mean": np.mean(paths, axis=0),
        "median": np.median(paths, axis=0),
        "p10": np.quantile(paths, 0.10, axis=0),
        "p25": np.quantile(paths, 0.25, axis=0),
        "p75": np.quantile(paths, 0.75, axis=0),
        "p90": np.quantile(paths, 0.90, axis=0),
    })
    df["exp_ret_from_t0"] = df["mean"] / df["mean"].iloc[0] - 1.0
    return df


def path_level_probs(paths: np.ndarray, up_factor=1.05, down_factor=0.95):
    S0 = paths[:,0][:,None]
    hit_up = (paths >= (S0*up_factor)).any(axis=1).mean()
    hit_down = (paths <= (S0*down_factor)).any(axis=1).mean()
    term = paths[:,-1]
    return dict(
        prob_hit_up=float(hit_up),
        prob_hit_down=float(hit_down),
        term_mean=float(term.mean()),
        term_median=float(np.median(term)),
        term_p10=float(np.quantile(term, 0.10)),
        term_p90=float(np.quantile(term, 0.90)),
        exp_ret_30d=float(term.mean()/paths[:,0].mean() - 1.0)
    )

# --------------------------
# Fit regimes & prepare params from history
# --------------------------

def fit_regimes_and_params(feats: pd.DataFrame, n_regimes=3, max_iter=200, tol=1e-4):
    X = np.column_stack([feats["ret"].values, feats["vol"].values])
    labels, _ = kmeans(X, k=n_regimes, max_iter=max_iter, tol=tol, seed=42)
    reg_labels, mapping = label_regimes_by_return(labels, feats["ret"].values, n_regimes)
    P = estimate_markov_transition(reg_labels, n_states=n_regimes)
    params = {}
    for s in range(n_regimes):
        mask = (reg_labels==s)
        mu_ann = float(np.nanmean(feats.loc[mask, "ret"]) * 252.0)
        sig_ann = float(np.nanstd(feats.loc[mask, "ret"]) * np.sqrt(252.0))
        # fallback for empty regime
        if not np.isfinite(mu_ann): mu_ann = 0.0
        if not np.isfinite(sig_ann) or sig_ann <= 0: sig_ann = float(np.nanstd(feats["ret"]) * np.sqrt(252.0))
        params[s] = {"mu": mu_ann, "sigma": sig_ann}
    # pick the last observed regime as start state
    start_state = int(reg_labels[-1])
    return P, params, start_state


# --------------------------
# Multi-Stock Analysis Report
# --------------------------

def generate_multi_stock_report(summary_all: Dict[str, dict], weights: dict, artifacts_dir: str):
    """Generate comprehensive multi-stock analysis report."""
    
    # Create analysis dataframe
    analysis_data = []
    for symbol, summary in summary_all.items():
        analysis_data.append({
            'Symbol': symbol,
            'Current_Price': summary.get('S0', summary.get('term_mean', 0)),
            'Expected_Return_30d': summary.get('exp_ret_30d', 0),
            'Prob_Hit_Plus5': summary.get('prob_hit_up', 0),
            'Prob_Hit_Minus5': summary.get('prob_hit_down', 0),
            'Target_Price_Mean': summary.get('term_mean', 0),
            'Target_Price_Median': summary.get('term_median', 0),
            'Price_Range_P10': summary.get('term_p10', 0),
            'Price_Range_P90': summary.get('term_p90', 0),
            'Portfolio_Weight': weights.get(symbol, 0.0)
        })
    
    df = pd.DataFrame(analysis_data)
    df = df.sort_values('Expected_Return_30d', ascending=False)
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("🎯 MULTI-STOCK ANALYSIS REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Symbols Analyzed: {', '.join(df['Symbol'].tolist())}")
    report_lines.append("")
    
    # Summary table
    report_lines.append("📊 30-DAY FORECAST SUMMARY")
    report_lines.append("-" * 80)
    report_lines.append(f"{'Symbol':<8} {'Exp Return':<12} {'Prob +5%':<10} {'Prob -5%':<10} {'Portfolio %':<12}")
    report_lines.append("-" * 80)
    
    for _, row in df.iterrows():
        symbol = row['Symbol']
        exp_ret = f"{row['Expected_Return_30d']:.2%}"
        prob_up = f"{row['Prob_Hit_Plus5']:.1%}"
        prob_down = f"{row['Prob_Hit_Minus5']:.1%}"
        weight = f"{row['Portfolio_Weight']:.1%}"
        
        # Add emoji indicators
        if row['Expected_Return_30d'] > 0.2:  # >20%
            symbol += " 🚀"
        elif row['Expected_Return_30d'] > 0.05:  # >5%
            symbol += " 📈"
        elif row['Expected_Return_30d'] < 0:
            symbol += " 📉"
        
        report_lines.append(f"{symbol:<8} {exp_ret:<12} {prob_up:<10} {prob_down:<10} {weight:<12}")
    
    report_lines.append("")
    
    # Top performer analysis
    top_stock = df.iloc[0]
    report_lines.append("🏆 TOP PERFORMER ANALYSIS")
    report_lines.append("-" * 50)
    report_lines.append(f"Symbol: {top_stock['Symbol']}")
    report_lines.append(f"Current Price: ${top_stock['Current_Price']:.2f}")
    report_lines.append(f"Expected 30-Day Return: {top_stock['Expected_Return_30d']:.2%}")
    report_lines.append(f"Target Price (Mean): ${top_stock['Target_Price_Mean']:.2f}")
    report_lines.append(f"Target Price (Median): ${top_stock['Target_Price_Median']:.2f}")
    report_lines.append(f"Price Range (P10-P90): ${top_stock['Price_Range_P10']:.2f} - ${top_stock['Price_Range_P90']:.2f}")
    report_lines.append(f"Probability of +5% gain: {top_stock['Prob_Hit_Plus5']:.1%}")
    report_lines.append(f"Recommended Portfolio Weight: {top_stock['Portfolio_Weight']:.1%}")
    report_lines.append("")
    
    # Risk analysis
    report_lines.append("⚠️  RISK ANALYSIS")
    report_lines.append("-" * 30)
    high_risk = df[df['Prob_Hit_Minus5'] > 0.6]
    if len(high_risk) > 0:
        report_lines.append("High Risk Stocks (>60% chance of -5%):")
        for _, row in high_risk.iterrows():
            report_lines.append(f"  • {row['Symbol']}: {row['Prob_Hit_Minus5']:.1%} chance of -5% loss")
    else:
        report_lines.append("✅ No high-risk stocks identified")
    
    report_lines.append("")
    
    # Portfolio recommendations
    report_lines.append("💼 PORTFOLIO RECOMMENDATIONS")
    report_lines.append("-" * 40)
    report_lines.append("Suggested Allocation (Risk-Adjusted):")
    for _, row in df.iterrows():
        if row['Portfolio_Weight'] > 0:
            risk_level = "High" if row['Prob_Hit_Minus5'] > 0.6 else "Medium" if row['Prob_Hit_Minus5'] > 0.4 else "Low"
            report_lines.append(f"  • {row['Symbol']}: {row['Portfolio_Weight']:.1%} (Risk: {risk_level})")
    
    report_lines.append("")
    
    # Key insights
    report_lines.append("💡 KEY INSIGHTS")
    report_lines.append("-" * 20)
    
    # Best opportunity
    best_opportunity = df.iloc[0]
    if best_opportunity['Expected_Return_30d'] > 0.1:  # >10%
        report_lines.append(f"🎯 Exceptional Opportunity: {best_opportunity['Symbol']} shows {best_opportunity['Expected_Return_30d']:.1%} expected return")
    
    # High confidence plays
    high_confidence = df[df['Prob_Hit_Plus5'] > 0.8]
    if len(high_confidence) > 0:
        symbols = ', '.join(high_confidence['Symbol'].tolist())
        report_lines.append(f"🔥 High Confidence Plays: {symbols} (>80% chance of +5%)")
    
    # Conservative options
    conservative = df[(df['Prob_Hit_Minus5'] < 0.4) & (df['Expected_Return_30d'] > 0)]
    if len(conservative) > 0:
        symbols = ', '.join(conservative['Symbol'].tolist())
        report_lines.append(f"🛡️  Conservative Growth: {symbols} (low downside risk)")
    
    report_lines.append("")
    report_lines.append("📁 DETAILED FILES GENERATED:")
    report_lines.append(f"  • Individual forecasts: {artifacts_dir}/<SYMBOL>_forecast_30d.csv")
    report_lines.append(f"  • Detailed summaries: {artifacts_dir}/<SYMBOL>_summary.json")
    report_lines.append(f"  • Portfolio allocation: {artifacts_dir}/portfolio_suggestion.json")
    report_lines.append(f"  • This report: {artifacts_dir}/multi_stock_analysis.txt")
    report_lines.append("")
    report_lines.append("⚠️  DISCLAIMER: This analysis is for educational purposes only.")
    report_lines.append("   Past performance does not guarantee future results.")
    report_lines.append("=" * 80)
    
    # Save report
    report_text = "\n".join(report_lines)
    report_path = os.path.join(artifacts_dir, "multi_stock_analysis.txt")
    with open(report_path, "w", encoding='utf-8') as f:
        f.write(report_text)
    
    # Also save analysis dataframe
    df.to_csv(os.path.join(artifacts_dir, "stock_comparison_table.csv"), index=False)
    
    # Print to console
    print("\n" + report_text)
    
    return report_path

# --------------------------
# Main routine
# --------------------------

def main():
    p = argparse.ArgumentParser(description="30-day stock predictor (regimes + jump-diffusion)")
    p.add_argument("--use_real_data", action="store_true")
    p.add_argument("--download_data", action="store_true", help="Download data using yfinance")
    p.add_argument("--csv_files", nargs="+", help="Custom CSV files. Format: 'SYMBOL:path' or just 'path' (uses filename)")
    p.add_argument("--symbols", nargs="+", default=list(DEFAULTS["symbols"]))
    p.add_argument("--data_dir", default=DEFAULTS["data_dir"])    
    p.add_argument("--artifacts_dir", default=DEFAULTS["artifacts_dir"])    
    p.add_argument("--start", default=DEFAULTS["start"])    
    p.add_argument("--end", default=DEFAULTS["end"])    
    p.add_argument("--horizon", type=int, default=DEFAULTS["horizon_days"])    
    p.add_argument("--sims", type=int, default=DEFAULTS["n_sims"])    
    
    args = p.parse_args()

    ensure_dir(args.artifacts_dir)
    ensure_dir(args.data_dir)

    # Download data if requested
    if args.download_data:
        download_start = args.start or "2020-01-01"
        download_stock_data(args.symbols, start_date=download_start, 
                           end_date=args.end, data_dir=args.data_dir)

    # Data loading
    if args.csv_files:
        # Load custom CSV files
        data_map = load_custom_csvs(args.csv_files,
                                   start=args.start, end=args.end,
                                   vol_lookback=DEFAULTS["vol_lookback"])
        # Update symbols list from loaded data
        args.symbols = list(data_map.keys())
    elif args.use_real_data or args.download_data:
        # Load from data directory
        data_map = load_symbol_csvs(args.data_dir, args.symbols,
                                    start=args.start, end=args.end,
                                    vol_lookback=DEFAULTS["vol_lookback"])
    else:
        # Generate synthetic data
        data_map = make_synth(tuple(args.symbols))

    summary_all: Dict[str, dict] = {}
    for sym in args.symbols:
        feats = data_map[sym].copy()
        S0 = float(feats["Close"].iloc[-1])

        # Regimes + Jumps
        P, reg_params, start_state = fit_regimes_and_params(
            feats, n_regimes=DEFAULTS["n_regimes"],
            max_iter=DEFAULTS["kmeans_max_iter"],
            tol=DEFAULTS["kmeans_tol"]
        )
        jp = calibrate_jump_params(feats["ret"].values, k_sigma=DEFAULTS["jump_sigma_k"])

        # Simulate next 30 days
        paths = simulate_paths(
            S0=S0,
            horizon_days=args.horizon,
            n_sims=args.sims,
            dt=DEFAULTS["dt"],
            regime_P=P,
            regime_params=reg_params,
            jump_params=jp,
            start_state=start_state,
            seed=123
        )

        # Per-day table & 30-day summary
        day_tbl = per_day_summary(paths)
        day_tbl.to_csv(os.path.join(args.artifacts_dir, f"{sym}_forecast_30d.csv"), index=False)

        probs = path_level_probs(paths, up_factor=1.05, down_factor=0.95)
        with open(os.path.join(args.artifacts_dir, f"{sym}_summary.json"), "w") as f:
            json.dump({
                "symbol": sym,
                "S0": S0,
                "jump_params": jp,
                "regime_params": reg_params,
                "transition_P": P.tolist(),
                "summary": probs
            }, f, indent=2)

        summary_all[sym] = {
            "S0": S0,
            **probs  # Unpack all probability metrics
        }

        # Optional: save raw paths (big file)
        # np.save(os.path.join(args.artifacts_dir, f"{sym}_paths.npy"), paths)

        print(f"[{sym}] 30d exp ret: {probs['exp_ret_30d']:.4f} | P(hit +5%): {probs['prob_hit_up']:.3f} | P(hit -5%): {probs['prob_hit_down']:.3f}")

    # Portfolio suggestion: long-only, weight by (exp_ret_30d)+ floor at 0
    weights = {}
    raw = np.array([max(0.0, summary_all[s]["exp_ret_30d"]) for s in args.symbols], dtype=float)
    total = raw.sum()
    if total > 0:
        w = raw / total
        weights = {sym: float(w[i]) for i, sym in enumerate(args.symbols)}
    with open(os.path.join(args.artifacts_dir, "portfolio_suggestion.json"), "w") as f:
        json.dump({"weights_long_only": weights, "symbols": args.symbols}, f, indent=2)

    # Generate comprehensive multi-stock analysis report (if multiple stocks)
    if len(args.symbols) > 1:
        print("\n" + "="*60)
        print("🎯 GENERATING COMPREHENSIVE ANALYSIS REPORT...")
        print("="*60)
        report_path = generate_multi_stock_report(summary_all, weights, args.artifacts_dir)
        print(f"\n📊 Multi-stock analysis report saved to: {report_path}")
    else:
        print("Artifacts written to:", args.artifacts_dir)
        print("Portfolio (toy):", weights)


if __name__ == "__main__":
    main()
