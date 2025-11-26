"""
Main training script for connector experiments.

Usage:
    python scripts/train_connector.py --config config/linear_config.yaml
    python scripts/train_connector.py --config config/mlp_config.yaml --resume checkpoints/mlp/latest.pt
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.training.trainer import main

if __name__ == "__main__":
    main()
