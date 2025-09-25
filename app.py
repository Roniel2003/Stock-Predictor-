# Ronin Predictions - Advanced Stock Forecasting Dashboard
# Flask web application for the stock predictor

from flask import Flask, render_template, request, jsonify, send_file
import os
import json
import pandas as pd
import subprocess
import threading
import time
from datetime import datetime
import tempfile

app = Flask(__name__)
app.config['SECRET_KEY'] = 'ronin-predictions-2025'

# Global variables for analysis status
analysis_status = {
    'running': False,
    'progress': 0,
    'message': 'Ready',
    'results': None,
    'error': None
}

@app.route('/')
def dashboard():
    """Main dashboard page"""
    return render_template('dashboard.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_stocks():
    """Start stock analysis"""
    global analysis_status
    
    if analysis_status['running']:
        return jsonify({'error': 'Analysis already running'}), 400
    
    data = request.get_json()
    symbols = data.get('symbols', [])
    sims = data.get('sims', 3000)
    horizon = data.get('horizon', 30)
    
    if not symbols:
        return jsonify({'error': 'No symbols provided'}), 400
    
    # Start analysis in background thread
    thread = threading.Thread(target=run_analysis, args=(symbols, sims, horizon))
    thread.daemon = True
    thread.start()
    
    return jsonify({'message': 'Analysis started', 'symbols': symbols})

@app.route('/api/status')
def get_status():
    """Get current analysis status"""
    return jsonify(analysis_status)

@app.route('/api/results')
def get_results():
    """Get analysis results"""
    if analysis_status['results']:
        return jsonify(analysis_status['results'])
    return jsonify({'error': 'No results available'}), 404

@app.route('/api/download/<filename>')
def download_file(filename):
    """Download generated files"""
    artifacts_dir = './artifacts'
    file_path = os.path.join(artifacts_dir, filename)
    
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

def run_analysis(symbols, sims, horizon):
    """Run stock analysis in background"""
    global analysis_status
    
    try:
        analysis_status.update({
            'running': True,
            'progress': 10,
            'message': f'Downloading data for {", ".join(symbols)}...',
            'error': None
        })
        
        analysis_status['progress'] = 30
        analysis_status['message'] = 'Running Monte Carlo simulations...'
        
        # Use direct method to avoid subprocess encoding issues
        import run_simple as simple
        result = simple.run_analysis_direct(symbols, sims, horizon)
        
        if result['success']:
            analysis_status['progress'] = 80
            analysis_status['message'] = 'Processing results...'
            
            # Load results
            results = load_analysis_results(symbols)
            
            analysis_status.update({
                'running': False,
                'progress': 100,
                'message': 'Analysis complete!',
                'results': results
            })
        else:
            analysis_status.update({
                'running': False,
                'progress': 0,
                'message': 'Analysis failed',
                'error': result.get('error', 'Unknown error occurred')
            })
            
    except Exception as e:
        analysis_status.update({
            'running': False,
            'progress': 0,
            'message': 'Analysis failed',
            'error': str(e)
        })

def load_analysis_results(symbols):
    """Load analysis results from generated files"""
    results = {
        'symbols': symbols,
        'timestamp': datetime.now().isoformat(),
        'summary': [],
        'portfolio': {},
        'report_available': False
    }
    
    try:
        # Load individual summaries
        for symbol in symbols:
            summary_path = f'./artifacts/{symbol}_summary.json'
            if os.path.exists(summary_path):
                with open(summary_path, 'r') as f:
                    summary_data = json.load(f)
                    if 'summary' in summary_data:
                        results['summary'].append({
                            'symbol': symbol,
                            'current_price': summary_data.get('S0', 0),
                            'expected_return': summary_data['summary'].get('exp_ret_30d', 0),
                            'prob_up': summary_data['summary'].get('prob_hit_up', 0),
                            'prob_down': summary_data['summary'].get('prob_hit_down', 0),
                            'target_mean': summary_data['summary'].get('term_mean', 0),
                            'target_median': summary_data['summary'].get('term_median', 0),
                            'price_p10': summary_data['summary'].get('term_p10', 0),
                            'price_p90': summary_data['summary'].get('term_p90', 0)
                        })
        
        # Load portfolio suggestion
        portfolio_path = './artifacts/portfolio_suggestion.json'
        if os.path.exists(portfolio_path):
            with open(portfolio_path, 'r') as f:
                portfolio_data = json.load(f)
                results['portfolio'] = portfolio_data.get('weights_long_only', {})
        
        # Check if multi-stock report exists
        report_path = './artifacts/multi_stock_analysis.txt'
        results['report_available'] = os.path.exists(report_path)
        
        # Sort by expected return
        results['summary'].sort(key=lambda x: x['expected_return'], reverse=True)
        
    except Exception as e:
        print(f"Error loading results: {e}")
    
    return results

if __name__ == '__main__':
    # Ensure artifacts directory exists
    os.makedirs('./artifacts', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
