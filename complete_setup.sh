#!/bin/bash
# COMPLETE FRESH SETUP - Installs everything from scratch

set -e  # Exit on any error

echo "╔════════════════════════════════════════════════════════╗"
echo "║  MULTIMODAL LLM PROJECT - COMPLETE FRESH SETUP        ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""

# Get project directory
PROJECT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_DIR"

echo "📁 Project directory: $PROJECT_DIR"
echo ""

# Check if venv exists
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment already exists!"
    echo "   Delete it first? (y/n)"
    read -r response
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        echo "   Removing old venv..."
        rm -rf venv
    else
        echo "   Keeping existing venv"
    fi
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 1/6: Creating virtual environment..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 -m venv venv
echo "✅ Virtual environment created"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 2/6: Activating virtual environment..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
source venv/bin/activate
echo "✅ Virtual environment activated"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 3/6: Upgrading pip..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip install --upgrade pip setuptools wheel --quiet
echo "✅ Pip upgraded"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 4/6: Installing dependencies (this takes 5-10 min)..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

echo "  [1/9] Installing numpy..."
pip install "numpy<2.0" --quiet

echo "  [2/9] Installing pyarrow..."
pip install pyarrow==14.0.1 --quiet

echo "  [3/9] Installing datasets..."
pip install datasets==2.14.0 --quiet

echo "  [4/9] Installing PyTorch (this is the big one)..."
pip install torch torchvision torchaudio --quiet

echo "  [5/9] Installing transformers..."
pip install transformers==4.36.0 --quiet

echo "  [6/9] Installing pycocotools..."
pip install pycocotools --quiet

echo "  [7/9] Installing evaluate..."
pip install evaluate --quiet

echo "  [8/9] Installing utilities..."
pip install pillow PyYAML tensorboard tqdm accelerate requests --quiet

echo "  [9/9] All dependencies installed!"
echo "✅ Dependencies installed"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 5/6: Verifying installation..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python << 'PYEOF'
import sys
success = True

packages = {
    'numpy': 'numpy',
    'pyarrow': 'pyarrow',
    'torch': 'torch',
    'transformers': 'transformers',
    'datasets': 'datasets',
    'pycocotools': 'pycocotools.coco',
    'evaluate': 'evaluate',
    'PIL': 'pillow',
}

print("")
for display_name, import_name in packages.items():
    try:
        module = __import__(import_name.split('.')[0])
        if hasattr(module, '__version__'):
            version = module.__version__
        else:
            version = "installed"
        print(f"  ✓ {display_name:15} {version}")
    except ImportError as e:
        print(f"  ✗ {display_name:15} FAILED: {e}")
        success = False

print("")
if success:
    print("✅ All packages verified!")
    sys.exit(0)
else:
    print("❌ Some packages failed to install")
    sys.exit(1)
PYEOF

if [ $? -ne 0 ]; then
    echo ""
    echo "⚠️  Some packages failed to install. Check errors above."
    exit 1
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 6/6: Setting up COCO dataset loader..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
./setup_real_coco.sh
echo "✅ COCO loader setup complete"

echo ""
echo "╔════════════════════════════════════════════════════════╗"
echo "║              ✅ SETUP COMPLETE!                        ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""
echo "🎉 Everything is ready to go!"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "NEXT STEPS:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "1. Activate environment (every time you open a new terminal):"
echo "   source venv/bin/activate"
echo ""
echo "2. Set PYTHONPATH:"
echo "   export PYTHONPATH=\"\${PYTHONPATH}:\$(pwd)\""
echo ""
echo "3. Train Linear connector (auto-downloads COCO):"
echo "   python scripts/train_connector.py --config config/linear_config.yaml"
echo ""
echo "4. Monitor training:"
echo "   tensorboard --logdir runs/"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "💡 Tip: Training will download COCO dataset (~19GB) on first run"
echo "   This takes 20-30 minutes, then training starts automatically."
echo ""
