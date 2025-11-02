#!/usr/bin/env python3
"""
Simple script to launch TensorBoard for the virtual cell model experiments.
"""

import sys
import os

if __name__ == '__main__':
    # Change to script directory to ensure logdir path is correct
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Set up command line arguments for TensorBoard
    sys.argv = [
        'tensorboard',
        '--logdir', 'experiments',
        '--port', '6006',
        '--bind_all'
    ]
    
    # Import and run TensorBoard main function
    from tensorboard.main import run_main
    
    print(f"\n{'='*60}")
    print(f"Starting TensorBoard...")
    print(f"Log directory: {os.path.abspath('experiments')}")
    print(f"{'='*60}")
    print("TensorBoard will open at http://localhost:6006")
    print("Press Ctrl+C to stop TensorBoard\n")
    
    try:
        run_main()
    except KeyboardInterrupt:
        print("\nStopping TensorBoard...")

