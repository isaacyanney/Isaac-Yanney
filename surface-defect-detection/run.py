#!/usr/bin/env python3
"""
CLI wrapper for training and evaluation.
Simplified interface for running experiments.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.training.train import main as train_main
from src.training.eval import main as eval_main


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Train:    python run.py train --config <config_path>")
        print("  Evaluate: python run.py eval --config <config_path> --checkpoint <checkpoint_path>")
        sys.exit(1)
    
    command = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]  # Remove command from args
    
    if command == 'train':
        train_main()
    elif command == 'eval':
        eval_main()
    else:
        print(f"Unknown command: {command}")
        print("Available commands: train, eval")
        sys.exit(1)
