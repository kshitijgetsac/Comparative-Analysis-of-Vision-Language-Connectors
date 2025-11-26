#!/bin/bash
# SUPER SIMPLE INSTALL - No failures allowed!

echo "🚀 Installing multimodal LLM project dependencies..."
echo ""

# Check we're in the right place
if [ ! -f "scripts/train_connector.py" ]; then
    echo "❌ Error: Run this from the multimodal_llm_project directory"
    exit 1
fi

# Create venv if needed
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate
echo "Activating venv..."
source venv/bin/activate

# Install in exact order
echo ""
echo "Step 1/6: Upgrading pip..."
pip install -q --upgrade pip wheel setuptools

echo "Step 2/6: Installing numpy (< 2.0)..."
pip install -q "numpy<2.0"

echo "Step 3/6: Installing pyarrow..."
pip install -q pyarrow==14.0.1

echo "Step 4/6: Installing datasets..."
pip install -q datasets==2.14.0

echo "Step 5/6: Installing PyTorch..."
pip install -q torch torchvision torchaudio

echo "Step 6/6: Installing remaining packages..."
pip install -q transformers==4.36.0 evaluate pillow PyYAML tensorboard tqdm accelerate

echo ""
echo "✅ Installation complete!"
echo ""
echo "Testing imports..."
python << 'EOF'
try:
    import numpy
    import pyarrow  
    import torch
    import datasets
    import transformers
    print(f"✓ numpy: {numpy.__version__}")
    print(f"✓ pyarrow: {pyarrow.__version__}")
    print(f"✓ torch: {torch.__version__}")
    print(f"✓ datasets: {datasets.__version__}")
    print(f"✓ transformers: {transformers.__version__}")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 All good! Now run:"
    echo "   source venv/bin/activate"
    echo "   export PYTHONPATH=\"\${PYTHONPATH}:\$(pwd)\""
    echo "   python scripts/train_connector.py --config config/linear_config.yaml"
else
    echo ""
    echo "⚠️  Something went wrong. Try manual installation:"
    echo "   pip install 'numpy<2.0' pyarrow==14.0.1 datasets==2.14.0"
fi
