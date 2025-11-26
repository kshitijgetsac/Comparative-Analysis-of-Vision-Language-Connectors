#!/bin/bash
# Setup for REAL COCO data using torchvision COCO API

echo "🔧 Setting up REAL COCO dataset loader..."

cd "$(dirname "$0")"

# Backup original
if [ ! -f src/data/dataset.py.backup ]; then
    cp src/data/dataset.py src/data/dataset.py.backup
fi

# Install pycocotools if needed
echo "Installing pycocotools..."
pip install pycocotools

# Replace dataset.py with reliable version
cat > src/data/dataset.py << 'EOF'
# Using reliable COCO loader with official COCO API
from src.data.reliable_coco import ReliableCOCODataset as COCOCaptionDataset
from src.data.reliable_coco import collate_fn, create_dataloaders

__all__ = ['COCOCaptionDataset', 'collate_fn', 'create_dataloaders']
EOF

echo ""
echo "✅ Setup complete!"
echo ""
echo "This will download REAL COCO data on first run:"
echo "  - Train: ~18GB (118k images)"
echo "  - Val: ~1GB (5k images)"
echo "  - Download time: 15-30 minutes (one-time)"
echo ""
echo "To train:"
echo "  source venv/bin/activate"
echo "  export PYTHONPATH=\"\${PYTHONPATH}:\$(pwd)\""
echo "  python scripts/train_connector.py --config config/linear_config.yaml"
echo ""
echo "Training will automatically download COCO if not present!"
