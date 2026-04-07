#!/usr/bin/env python3
"""Run the ML pipeline setup."""

import subprocess
import sys

try:
    print("Step 1: Generating synthetic data...")
    result = subprocess.run([sys.executable, "/vercel/share/v0-project/generate_data.py"], check=True)
    
    print("\nStep 2: Training model...")
    result = subprocess.run([sys.executable, "/vercel/share/v0-project/train_model.py"], check=True)
    
    print("\n" + "="*60)
    print("Setup Complete!")
    print("="*60)
except subprocess.CalledProcessError as e:
    print(f"Error: {e}")
    sys.exit(1)
