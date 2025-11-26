#!/bin/bash
# Quick patch to use working dataset (no HuggingFace datasets library issues)

echo "🔧 Patching dataset loader..."

cd "$(dirname "$0")"

# Backup original
cp src/data/dataset.py src/data/dataset.py.backup

# Create patched version
cat > src/data/dataset.py << 'EOF'
# Patched to use simple working dataset
from src.data.working_dataset import SimpleImageCaptionDataset as COCOCaptionDataset
from src.data.working_dataset import collate_fn

__all__ = ['COCOCaptionDataset', 'collate_fn']
EOF

echo "✅ Patched! Now using simple dataset loader."
echo ""
echo "This will use dummy data for instant testing."
echo "To use real data, download Flickr8k to ./data/flickr8k/"
echo ""
echo "Run training:"
echo "  source venv/bin/activate"
echo "  export PYTHONPATH=\"\${PYTHONPATH}:\$(pwd)\""
echo "  python scripts/train_connector.py --config config/linear_config.yaml"
