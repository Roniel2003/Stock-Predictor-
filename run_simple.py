# Ultra-simple analysis runner without subprocess issues
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import our predictor directly
from stock_30d_predictor import main as run_predictor

def run_analysis_direct(symbols, sims, horizon):
    """Run analysis by calling the main function directly"""
    try:
        # Save original sys.argv
        original_argv = sys.argv.copy()
        
        # Set up arguments for the predictor
        sys.argv = [
            'stock_30d_predictor.py',
            '--download_data',
            '--symbols'
        ] + symbols + [
            '--sims', str(sims),
            '--horizon', str(horizon)
        ]
        
        # Run the predictor
        run_predictor()
        
        # Restore original argv
        sys.argv = original_argv
        
        return {'success': True, 'error': None}
        
    except Exception as e:
        # Restore original argv
        sys.argv = original_argv
        return {'success': False, 'error': str(e)}

if __name__ == '__main__':
    # Test
    result = run_analysis_direct(['AAPL'], 1000, 30)
    print(f"Result: {result}")
