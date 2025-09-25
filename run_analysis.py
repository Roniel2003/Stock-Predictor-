# Simple wrapper to run analysis without encoding issues
import sys
import os
import json
import subprocess

def run_stock_analysis(symbols, sims, horizon):
    """Run stock analysis with proper encoding handling"""
    try:
        # Change to the correct directory
        os.chdir(r'C:\Users\Ronie\CascadeProjects\windsurf-project-2')
        
        # Build command as a list
        cmd = [
            sys.executable,  # Use current Python interpreter
            'stock_30d_predictor.py',
            '--download_data',
            '--symbols'
        ] + symbols + [
            '--sims', str(sims),
            '--horizon', str(horizon)
        ]
        
        # Run with proper encoding
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'
        
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True,
            encoding='utf-8',
            errors='replace',
            env=env
        )
        
        return {
            'success': result.returncode == 0,
            'stdout': result.stdout,
            'stderr': result.stderr,
            'returncode': result.returncode
        }
        
    except Exception as e:
        return {
            'success': False,
            'stdout': '',
            'stderr': str(e),
            'returncode': -1
        }

if __name__ == '__main__':
    # Test run
    symbols = ['AAPL', 'MSFT']
    result = run_stock_analysis(symbols, 1000, 30)
    print(f"Success: {result['success']}")
    if not result['success']:
        print(f"Error: {result['stderr']}")
