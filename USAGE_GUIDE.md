# Multimodal LLM Project - Usage Guide

This guide walks you through the complete workflow for training and evaluating multimodal connectors.

## Table of Contents
1. [Setup](#setup)
2. [Data Preparation](#data-preparation)
3. [Training](#training)
4. [Evaluation](#evaluation)
5. [Analysis](#analysis)
6. [LoRA Pilot](#lora-pilot)
7. [Troubleshooting](#troubleshooting)

## Setup

### 1. Install Dependencies

```bash
# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Mac/Linux

# Install requirements
pip install -r requirements.txt

# Install NLTK data for evaluation metrics
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### 2. Verify Installation

```bash
# Test connector implementations
python src/models/connectors.py

# Test multimodal model
python src/models/multimodal_model.py
```

## Data Preparation

### Option 1: Use Precomputed Features (Recommended for faster training)

```bash
# Precompute vision features for train and validation sets
python scripts/precompute_features.py \
    --split both \
    --vision_model openai/clip-vit-base-patch32 \
    --output_dir ./cache/features \
    --train_subset_size 5000 \
    --val_subset_size 500 \
    --batch_size 8 \
    --device mps  # or cuda, cpu
```

This will:
- Download COCO dataset automatically
- Extract vision features for 5000 training images
- Extract vision features for 500 validation images
- Save features to `./cache/features/`

**Time estimate:** ~30-45 minutes on MacBook Air M4

After precomputing, update your config files:
```yaml
use_precomputed_features: true
features_cache_dir: "./cache/features"
```

### Option 2: Train Without Precomputed Features

Set in config:
```yaml
use_precomputed_features: false
```

This will compute vision features on-the-fly during training (slower but uses less disk space).

## Training

### Train Linear Connector

```bash
python scripts/train_connector.py --config config/linear_config.yaml
```

**Expected time:** ~2-3 hours for 5 epochs on MacBook Air M4 (with precomputed features)

### Train MLP Connector

```bash
python scripts/train_connector.py --config config/mlp_config.yaml
```

### Train Cross-Attention Connector

```bash
python scripts/train_connector.py --config config/cross_attention_config.yaml
```

### Monitor Training

```bash
# View TensorBoard logs
tensorboard --logdir logs/

# Then open http://localhost:6006 in your browser
```

### Resume Training

```bash
python scripts/train_connector.py \
    --config config/linear_config.yaml \
    --resume checkpoints/linear/latest.pt
```

## Evaluation

### Generate Captions and Compute Metrics

```bash
python scripts/evaluate.py \
    --config config/linear_config.yaml \
    --checkpoint checkpoints/linear/best.pt \
    --num_samples 500 \
    --output_dir evaluation_results/linear \
    --max_new_tokens 50
```

This will:
- Generate captions for validation images
- Compute BLEU-1/2/3/4, ROUGE-L, METEOR scores
- Save metrics to `evaluation_results/linear/metrics.json`
- Save sample generations to `evaluation_results/linear/sample_generations.json`

**Expected time:** ~15-20 minutes

### Compare All Connectors

```bash
# Evaluate each connector
for connector in linear mlp cross_attention; do
    python scripts/evaluate.py \
        --config config/${connector}_config.yaml \
        --checkpoint checkpoints/${connector}/best.pt \
        --output_dir evaluation_results/${connector}
done
```

## Analysis

### Modality Gap Analysis

```bash
python src/evaluation/analysis.py \
    --config config/linear_config.yaml \
    --checkpoint checkpoints/linear/best.pt \
    --num_samples 500 \
    --output_dir analysis_results/linear
```

This generates:
- L2 norm distributions for vision/text embeddings
- PCA explained variance plots
- Cross-modal component similarity heatmaps
- Statistical comparisons

### Qualitative Analysis

You can create custom scripts or notebooks to:

1. **Test with blank images:**
```python
from src.models.multimodal_model import MultimodalLLM
import torch

model = MultimodalLLM(...)
# Load checkpoint
# Generate with blank/random images
```

2. **Compare greedy vs. beam search:**
Modify generation parameters in evaluation script

3. **Ablation studies:**
Modify connector architecture in `src/models/connectors.py`

## LoRA Pilot

### Train LoRA Adapters

```bash
python scripts/train_lora.py --config config/lora_config.yaml
```

This demonstrates:
- Lightweight adaptation with LoRA (rank 8 adapters)
- Training both connector AND language model adapters
- Feasibility on MacBook Air M4

**Note:** LoRA pilot uses smaller subset (1000 training samples) and is meant as a proof-of-concept.

## Troubleshooting

### Memory Issues

If you run out of memory:

1. **Reduce batch size:**
```yaml
batch_size: 2  # Instead of 4
gradient_accumulation_steps: 16  # Instead of 8
```

2. **Use smaller model:**
```yaml
language_model: "facebook/opt-350m"  # Instead of opt-1.3b
```

3. **Reduce dataset size:**
```yaml
train_subset_size: 2500  # Instead of 5000
```

4. **Use precomputed features** (saves ~2GB RAM)

### MPS Backend Issues

If you encounter MPS errors:

```bash
# Fall back to CPU
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Or use CPU explicitly
python scripts/train_connector.py --config config/linear_config.yaml
# (trainer will automatically detect device)
```

### Slow Training

1. **Use precomputed features** - speeds up training by ~3x
2. **Reduce image resolution** (modify dataset preprocessing)
3. **Reduce max_length** in config

### Dataset Download Issues

If COCO download fails:
- Check internet connection
- Try downloading dataset manually from HuggingFace
- Use smaller subset initially for testing

## Expected Results

Based on similar work, you should expect:

**Metrics (approximate, on 500 validation samples):**
- Linear Connector: BLEU-4 ~8-12, CIDEr ~20-30
- MLP Connector: BLEU-4 ~10-14, CIDEr ~25-35
- Cross-Attention: BLEU-4 ~12-16, CIDEr ~30-40

**Note:** These are rough estimates. Focus is on comparative trends rather than absolute performance.

## Timeline Checklist

- [ ] Week 1: Setup, data preparation, precompute features
- [ ] Week 2: Train linear connector, verify metrics
- [ ] Week 3: Train MLP connector, compare with linear
- [ ] Week 4: Train cross-attention, run modality gap analysis
- [ ] Week 5-6: LoRA pilot, final analysis, write report

## Tips for Success

1. **Start small:** Test with `train_subset_size: 100` first
2. **Monitor training:** Use TensorBoard to catch issues early
3. **Save checkpoints:** Training can take hours, save frequently
4. **Compare incrementally:** Don't train all models at once
5. **Document findings:** Keep notes on hyperparameters and results

## Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/index)
- [PEFT (LoRA) Documentation](https://huggingface.co/docs/peft/index)

## Support

For issues specific to this codebase:
1. Check error messages carefully
2. Verify config file syntax (YAML)
3. Ensure all dependencies are installed
4. Try with smaller subset first

Good luck with your experiments!
