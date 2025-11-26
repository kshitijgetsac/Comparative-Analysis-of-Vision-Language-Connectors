#!/bin/bash
# COMPLETE FRESH SETUP - Fixes all dependency issues

set -e  # Exit on error

echo "================================================"
echo "MULTIMODAL LLM PROJECT - FRESH SETUP"
echo "================================================"
echo ""

# Get project directory
PROJECT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_DIR"

echo "Working directory: $PROJECT_DIR"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Activated"

echo ""
echo "Installing dependencies with compatible versions..."
pip install --upgrade pip setuptools wheel

# Install numpy FIRST (critical for pyarrow compatibility)
echo "Installing numpy..."
pip install "numpy<2.0"

# Install pyarrow with compatible numpy
echo "Installing pyarrow..."
pip install pyarrow==14.0.1

# Install datasets
echo "Installing datasets..."
pip install datasets==2.14.0

# Install PyTorch
echo "Installing PyTorch..."
pip install torch torchvision torchaudio

# Install transformers and other packages
echo "Installing other packages..."
pip install transformers==4.36.0
pip install evaluate pillow PyYAML tensorboard tqdm accelerate

echo ""
echo "✓ All dependencies installed"

echo ""
echo "Setting PYTHONPATH..."
export PYTHONPATH="${PYTHONPATH}:${PROJECT_DIR}"

echo ""
echo "Testing imports..."
python << 'EOF'
try:
    import torch
    import transformers
    import datasets
    import pyarrow
    print("✓ All imports successful")
    print(f"  - PyTorch: {torch.__version__}")
    print(f"  - Transformers: {transformers.__version__}")
    print(f"  - Datasets: {datasets.__version__}")
    print(f"  - PyArrow: {pyarrow.__version__}")
except Exception as e:
    print(f"✗ Import error: {e}")
    exit(1)
EOF

echo ""
echo "================================================"
echo "✅ SETUP COMPLETE!"
echo "================================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Activate environment (every time you open terminal):"
echo "   source venv/bin/activate"
echo ""
echo "2. OPTION A - Quick test (no precompute):"
echo "   python scripts/train_connector.py --config config/linear_config.yaml"
echo ""
echo "3. OPTION B - Full pipeline (with precompute):"
echo "   python scripts/precompute_features.py --split both --train_subset_size 500 --val_subset_size 50"
echo "   python scripts/train_connector.py --config config/linear_config.yaml"
echo ""
echo "================================================"
