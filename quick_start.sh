#!/bin/bash
# Quick Start Script for Multimodal LLM Project
# This script walks you through the basic workflow

set -e  # Exit on error

echo "========================================"
echo "Multimodal LLM Project - Quick Start"
echo "========================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Download NLTK data
echo ""
echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('wordnet', quiet=True)"

# Test installation
echo ""
echo "Testing installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"

# Ask user what they want to do
echo ""
echo "What would you like to do?"
echo "1. Precompute vision features (recommended, ~30-45 min)"
echo "2. Train linear connector (~2-3 hours)"
echo "3. Run small test (5 min)"
echo "4. Exit and explore manually"
echo ""
read -p "Enter choice (1-4): " choice

case $choice in
    1)
        echo ""
        echo "Starting feature precomputation..."
        echo "This will download COCO dataset and extract vision features"
        python scripts/precompute_features.py \
            --split both \
            --train_subset_size 5000 \
            --val_subset_size 500 \
            --batch_size 8 \
            --device mps
        
        echo ""
        echo "Precomputation complete!"
        echo "Update your config files with:"
        echo "  use_precomputed_features: true"
        echo "  features_cache_dir: './cache/features'"
        ;;
    
    2)
        echo ""
        echo "Starting training with linear connector..."
        echo "This will take 2-3 hours on MacBook Air M4"
        echo ""
        read -p "Have you precomputed features? (y/n): " precomputed
        
        if [ "$precomputed" == "n" ]; then
            echo "Consider running option 1 first for faster training!"
            read -p "Continue anyway? (y/n): " continue
            if [ "$continue" != "y" ]; then
                exit 0
            fi
        fi
        
        python scripts/train_connector.py --config config/linear_config.yaml
        
        echo ""
        echo "Training complete!"
        echo "Check logs/ for TensorBoard logs"
        echo "Checkpoints saved in checkpoints/linear/"
        ;;
    
    3)
        echo ""
        echo "Running small test..."
        echo "This will verify everything works with a tiny subset"
        
        # Create test config
        cat > config/test_config.yaml << EOF
vision_model: "openai/clip-vit-base-patch32"
language_model: "facebook/opt-125m"
connector_type: "linear"
connector_kwargs:
  dropout: 0.1
train_subset_size: 50
val_subset_size: 10
max_length: 77
use_precomputed_features: false
num_epochs: 1
batch_size: 2
gradient_accumulation_steps: 2
learning_rate: 1e-4
weight_decay: 0.01
max_grad_norm: 1.0
warmup_ratio: 0.1
checkpoint_dir: "./checkpoints/test"
log_dir: "./logs/test"
seed: 42
EOF
        
        echo "Created test config with tiny subset (50 train, 10 val samples)"
        python scripts/train_connector.py --config config/test_config.yaml
        
        echo ""
        echo "Test complete! Everything is working."
        echo "Now you can run full experiments with larger datasets."
        ;;
    
    4)
        echo ""
        echo "Project is ready to use!"
        echo ""
        echo "Quick commands:"
        echo "  - Precompute features: python scripts/precompute_features.py --split both"
        echo "  - Train model: python scripts/train_connector.py --config config/linear_config.yaml"
        echo "  - Evaluate: python scripts/evaluate.py --config config/linear_config.yaml --checkpoint checkpoints/linear/best.pt"
        echo "  - View logs: tensorboard --logdir logs/"
        echo ""
        echo "See USAGE_GUIDE.md for detailed instructions"
        ;;
    
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac

echo ""
echo "========================================"
echo "Next steps:"
echo "1. Review USAGE_GUIDE.md for detailed instructions"
echo "2. Monitor training with: tensorboard --logdir logs/"
echo "3. Compare different connectors"
echo "4. Run modality gap analysis"
echo "========================================"
