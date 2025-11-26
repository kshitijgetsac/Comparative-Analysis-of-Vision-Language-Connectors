#!/bin/bash
# Quick fix for missing create_dataloaders function

echo "🔧 Fixing missing create_dataloaders function..."

cd "$(dirname "$0")"

# Add create_dataloaders to dataset.py
cat > src/data/dataset.py << 'EOF'
# Using reliable COCO loader with official COCO API  
from src.data.reliable_coco import ReliableCOCODataset as COCOCaptionDataset
from src.data.reliable_coco import collate_fn, create_dataloaders

__all__ = ['COCOCaptionDataset', 'collate_fn', 'create_dataloaders']
EOF

echo "✅ Fixed! create_dataloaders is now available."
echo ""
echo "Now you can run:"
echo "  source venv/bin/activate"
echo "  export PYTHONPATH=\"\${PYTHONPATH}:\$(pwd)\""
echo "  python scripts/train_connector.py --config config/linear_config.yaml"
