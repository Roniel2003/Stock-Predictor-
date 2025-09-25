# 🧠 Ronin Predictions - Advanced Stock Forecasting Platform

**A sophisticated stock prediction system with a stunning cyberpunk web dashboard.**

Combines Regime Switching + Jump-Diffusion + Monte Carlo simulation for professional-grade stock forecasting with global accessibility via ngrok.

![Ronin Predictions Dashboard](https://img.shields.io/badge/Dashboard-Live-00d4ff?style=for-the-badge&logo=flask)
![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web_App-green?style=for-the-badge&logo=flask)
![Ngrok](https://img.shields.io/badge/Ngrok-Global_Access-purple?style=for-the-badge&logo=ngrok)

## 🎯 Features

### 🖥️ **Web Dashboard**
- **Cyberpunk UI**: Dark theme with glowing blue accents
- **Real-time Analysis**: Live progress tracking with animated loading
- **Interactive Controls**: Easy stock symbol input and parameter selection
- **Beautiful Results**: Professional stock cards with key metrics
- **Portfolio Visualization**: Risk-adjusted allocation recommendations
- **Responsive Design**: Works on desktop, tablet, and mobile

### 📊 **Advanced Analytics**
- **Regime Detection**: Identifies market states (bull, bear, neutral) using K-means clustering
- **Jump-Diffusion Model**: Accounts for sudden price movements and continuous drift
- **Monte Carlo Simulation**: Generates thousands of possible price paths
- **Multi-Stock Analysis**: Comprehensive reports for portfolio optimization
- **Risk Assessment**: VaR, CVaR, and probability metrics

### 📈 **Data Sources**
- **Auto-Download**: Real-time data via Yahoo Finance (yfinance)
- **Custom CSV**: Load your own historical data
- **Synthetic Data**: Built-in demo mode for testing

## 🚀 Quick Start

### 1. Installation
```bash
# Clone or download the project
cd windsurf-project-2

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch Web Dashboard
```bash
python app.py
```

### 3. Make It Globally Accessible (Optional)

**Option A: Local Access Only**
Navigate to: <http://localhost:5000>

**Option B: Global Access with Ngrok**

```bash
# In a new terminal, set up ngrok (one-time setup)
ngrok config add-authtoken YOUR_NGROK_TOKEN

# Start ngrok tunnel
ngrok http 5000
```

Your dashboard will be live at: `https://your-unique-url.ngrok.io`

### 4. Run Analysis

1. Enter stock symbols (e.g., "AAPL, MSFT, GOOGL")
2. Select simulation count (1,000 - 10,000)
3. Choose forecast horizon (15-60 days)
4. Click "Launch Analysis"
5. Watch real-time progress and view results!

## 🖥️ Web Dashboard Usage

### **Analysis Control Panel**
- **Stock Symbols**: Enter comma-separated symbols (AAPL, MSFT, GOOGL, TSLA)
- **Simulations**: Choose complexity level
  - 1,000 (Fast) - Quick analysis
  - 3,000 (Balanced) - Recommended
  - 5,000 (Detailed) - High accuracy
  - 10,000 (Maximum) - Maximum precision
- **Forecast Horizon**: 15, 30, 45, or 60 days

### **Results Display**
- **Stock Cards**: Expected returns, probabilities, target prices
- **Portfolio Allocation**: Risk-adjusted weights
- **Performance Indicators**: Visual success/risk indicators
- **Downloadable Reports**: CSV and JSON files

## 💻 Command Line Usage

### Basic Analysis:
```bash
# Download and analyze multiple stocks
python stock_30d_predictor.py --download_data --symbols AAPL MSFT GOOGL --sims 3000

# Quick analysis with fewer simulations
python stock_30d_predictor.py --download_data --symbols TSLA --sims 1000 --horizon 30

# Extended forecast
python stock_30d_predictor.py --download_data --symbols SPY --horizon 60 --sims 5000
```

### Custom Data:
```bash
# Use your own CSV files
python stock_30d_predictor.py --csv_files /path/to/AAPL.csv /path/to/MSFT.csv

# Custom symbol names
python stock_30d_predictor.py --csv_files APPLE:/path/to/apple_data.csv MICROSOFT:/path/to/msft_data.csv
```

### Synthetic Demo:
```bash
# No data required - uses generated data
python stock_30d_predictor.py
```

## 📁 Output Files

### **Web Dashboard**
- Real-time results displayed in browser
- Downloadable reports via dashboard interface

### **Command Line**
- `artifacts/{SYMBOL}_forecast_30d.csv` - Daily price forecasts
- `artifacts/{SYMBOL}_summary.json` - Detailed analysis metrics
- `artifacts/multi_stock_analysis.txt` - Comprehensive report (multi-stock)
- `artifacts/stock_comparison_table.csv` - Comparison spreadsheet
- `artifacts/portfolio_suggestion.json` - Optimal portfolio weights

## 🔧 Configuration

### **CSV Data Format**
```csv
Date,Open,High,Low,Close,Volume
2023-01-03,130.28,130.90,124.17,125.07,112117500
2023-01-04,126.89,128.66,125.08,126.36,89113600
```

### **Command Line Options**
- `--symbols` - Stock symbols to analyze
- `--sims` - Number of Monte Carlo simulations (default: 10,000)
- `--horizon` - Forecast days (default: 30)
- `--start` - Start date (YYYY-MM-DD)
- `--end` - End date (YYYY-MM-DD)
- `--download_data` - Auto-download from Yahoo Finance
- `--csv_files` - Use custom CSV files

## 🧮 Model Architecture

1. **Data Preprocessing**: Returns, volatility, technical indicators
2. **Regime Classification**: K-means clustering on return/volatility space
3. **Markov Chain Modeling**: Regime transition probabilities
4. **Jump-Diffusion Fitting**: Parameter estimation for price jumps
5. **Monte Carlo Simulation**: Future path generation
6. **Risk Analytics**: VaR, CVaR, probability calculations
7. **Portfolio Optimization**: Risk-adjusted weight allocation

## 📦 Dependencies

```txt
numpy>=1.23
pandas>=1.5
yfinance>=0.2.18
flask>=2.3.0
```

## 🎨 Dashboard Features

### **Visual Design**
- Dark cyberpunk theme with blue circuit accents
- Animated "RONIN PREDICTIONS" logo with pulsing brain icon
- Glowing buttons and interactive elements
- Real-time progress bars and loading animations

### **User Experience**
- Intuitive control panel
- Live status updates
- Error handling with clear messages
- Mobile-responsive design
- Professional result presentation

## 🔥 Pro Tips

1. **Start with 3,000 simulations** for balanced speed/accuracy
2. **Use multiple stocks** to get portfolio allocation recommendations
3. **Check recent data** - model works best with current market conditions
4. **Monitor the dashboard** - watch real-time progress during analysis
5. **Download results** - save reports for further analysis

## ⚠️ Disclaimer

This tool is for educational and research purposes only. Past performance does not guarantee future results. The predictions are based on historical patterns and mathematical models, which may not reflect future market conditions. Always consult with financial professionals before making investment decisions.

## 🚀 Getting Started Examples

### **Beginner**: Quick Analysis
```bash
python app.py
# Open http://localhost:5000
# Enter: AAPL
# Click "Launch Analysis"
```

### **Intermediate**: Portfolio Analysis
```bash
python app.py
# Enter: AAPL, MSFT, GOOGL, TSLA
# Select: 3,000 simulations
# Get portfolio allocation recommendations
```

### **Advanced**: Custom Analysis
```bash
python stock_30d_predictor.py --download_data --symbols NVDA ORCL AMD --sims 10000 --horizon 45 --start 2020-01-01
```

**Ready to predict the future? Launch Ronin Predictions and start forecasting! 🎯**

---

## 📱 Screenshots

### Dashboard Interface
- Clean, professional cyberpunk design
- Real-time analysis progress
- Interactive stock input controls

### Results Display
- Beautiful stock performance cards
- Portfolio allocation visualization
- Risk assessment metrics

### Mobile Responsive
- Optimized for all screen sizes
- Touch-friendly interface
- Full functionality on mobile devices

---

*Ronin Predictions - Where AI meets Wall Street* 🤖💰
