# Getting Started with Multimodal LLM Project

Welcome! This guide will help you get started with training and evaluating multimodal vision-language connectors.

## Prerequisites Checklist

Before starting, ensure you have:

- [ ] MacBook Air M4 (or equivalent) with 10GB+ RAM
- [ ] Python 3.9 or later installed
- [ ] ~5GB free disk space
- [ ] Stable internet connection (for downloading datasets and models)
- [ ] Basic familiarity with PyTorch and command line

## Step-by-Step Setup

### Step 1: Initial Setup (5 minutes)

1. **Navigate to project directory**:
```bash
cd multimodal_llm_project
```

2. **Run dependency check**:
```bash
python check_requirements.py
```

If packages are missing:
```bash
pip install -r requirements.txt
```

3. **Download NLTK data**:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### Step 2: Test Installation (5 minutes)

Test that everything works with a tiny experiment:

```bash
# This creates a test config and runs 1 epoch with 50 samples
bash quick_start.sh
# Then choose option 3 (Run small test)
```

You should see:
- Dataset loading
- Model initialization
- Training progress bar
- Checkpoint saving

### Step 3: Precompute Features (30-45 minutes)

**This step is optional but HIGHLY RECOMMENDED** - it makes training 3x faster and uses less memory.

```bash
python scripts/precompute_features.py \
    --split both \
    --train_subset_size 5000 \
    --val_subset_size 500 \
    --batch_size 8 \
    --device mps  # or cpu if MPS issues
```

What this does:
- Downloads COCO 2017 dataset (~13GB, happens automatically)
- Processes 5000 training images
- Processes 500 validation images
- Saves extracted features to `./cache/features/` (~500MB)

**Time estimate**: 30-45 minutes on MacBook Air M4

While waiting, you can read through the code in `src/models/connectors.py` to understand the three connector types.

### Step 4: Train Your First Connector (2-3 hours)

Start with the Linear connector (simplest, fastest):

```bash
python scripts/train_connector.py --config config/linear_config.yaml
```

**What to expect:**
- Initial model loading: ~2-3 minutes
- Training progress bars showing loss
- Validation after each epoch
- Checkpoints saved to `checkpoints/linear/`
- Logs saved to `logs/linear/`

**Monitor training**:
Open another terminal and run:
```bash
tensorboard --logdir logs/
```
Then visit http://localhost:6006 in your browser.

**Training should show:**
- Loss decreasing from ~4.5 to ~2.3 over 5 epochs
- Validation loss tracking training loss
- Learning rate warmup then decay

### Step 5: Evaluate Your Model (15-20 minutes)

```bash
python scripts/evaluate.py \
    --config config/linear_config.yaml \
    --checkpoint checkpoints/linear/best.pt \
    --output_dir evaluation_results/linear \
    --num_samples 500
```

This will:
- Generate captions for 500 validation images
- Compute BLEU, ROUGE, METEOR scores
- Save metrics to `evaluation_results/linear/metrics.json`
- Save sample generations for inspection

**Expected results** (approximate):
- BLEU-4: 8-12
- ROUGE-L: 30-40
- METEOR: 15-20
- CIDEr: 20-30

### Step 6: Analyze Results (10 minutes)

```bash
python src/evaluation/analysis.py \
    --config config/linear_config.yaml \
    --checkpoint checkpoints/linear/best.pt \
    --output_dir analysis_results/linear \
    --num_samples 500
```

This generates:
- L2 norm distributions
- PCA explained variance plots
- Component similarity heatmaps

Plots are saved to `analysis_results/linear/`

## Next Steps

### Option A: Train Other Connectors

```bash
# MLP Connector (2.5-3.5 hours)
python scripts/train_connector.py --config config/mlp_config.yaml

# Cross-Attention Connector (3-4 hours)
python scripts/train_connector.py --config config/cross_attention_config.yaml
```

Then evaluate and analyze each one.

### Option B: Run LoRA Pilot

```bash
python scripts/train_lora.py --config config/lora_config.yaml
```

This demonstrates lightweight adaptation with only 1000 training samples.

### Option C: Explore and Experiment

- Modify connector architectures in `src/models/connectors.py`
- Adjust hyperparameters in config files
- Try different subset sizes
- Experiment with different vision/language models

## Common Issues and Solutions

### Issue: "Out of memory"

**Solution 1**: Reduce batch size
```yaml
# In your config file
batch_size: 2  # instead of 4
gradient_accumulation_steps: 16  # instead of 8
```

**Solution 2**: Use precomputed features
```yaml
use_precomputed_features: true
features_cache_dir: "./cache/features"
```

**Solution 3**: Use smaller model
```yaml
language_model: "facebook/opt-350m"  # instead of opt-1.3b
```

### Issue: "MPS backend error"

**Solution**: Fall back to CPU
```bash
# Set environment variable
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Or edit the config to use CPU
# The trainer will auto-detect available device
```

### Issue: "Dataset download fails"

**Solution**: Check internet connection and retry
```bash
# The dataset is downloaded automatically via HuggingFace
# If it fails, check:
# 1. Internet connection
# 2. Disk space (~13GB needed)
# 3. Try again - downloads resume automatically
```

### Issue: "Training is too slow"

**Solutions**:
1. Precompute features (3x speedup)
2. Reduce dataset size: `train_subset_size: 2500`
3. Reduce epochs: `num_epochs: 3`
4. Use smaller image resolution (edit dataset.py)

## Understanding Your Results

### Good Signs:
- ✅ Training loss decreasing steadily
- ✅ Validation loss tracking training loss (not diverging)
- ✅ BLEU scores in expected range (8-16)
- ✅ Generated captions are coherent

### Warning Signs:
- ⚠️ Loss plateaus immediately - check learning rate
- ⚠️ Validation loss much higher than training - overfitting
- ⚠️ NaN losses - reduce learning rate or check data
- ⚠️ Repetitive generated text - may need more training

### Comparing Connectors:

You should find:
1. **Linear** (baseline): Simplest, fastest, decent performance
2. **MLP**: Better than linear, ~10-15% improvement
3. **Cross-Attention**: Best performance, most parameters

## Project Timeline

Week-by-week suggested timeline:

**Week 1**: Setup, precompute features, train Linear connector
**Week 2**: Train MLP connector, compare with Linear
**Week 3**: Train Cross-Attention, run all evaluations
**Week 4**: Modality gap analysis, generate plots
**Week 5-6**: LoRA pilot, write report, create visualizations

## Getting Help

### Documentation:
1. **README.md** - Quick overview
2. **USAGE_GUIDE.md** - Comprehensive instructions (you're here!)
3. **PROJECT_SUMMARY.md** - Technical details
4. Code docstrings - Every function is documented

### Debugging:
1. Check error messages carefully
2. Verify config file syntax (YAML formatting)
3. Start with smallest possible test (50 samples, 1 epoch)
4. Use `--num_samples 10` for quick validation runs

### Monitoring:
```bash
# View training logs
tensorboard --logdir logs/

# Check checkpoint files
ls -lh checkpoints/linear/

# View generated captions
cat evaluation_results/linear/sample_generations.json | head -20
```

## Tips for Success

1. **Start Small**: Always test with tiny subsets first
2. **Save Often**: Training takes hours, checkpoints are automatic but verify they're saving
3. **Monitor Actively**: Keep TensorBoard open during training
4. **Document Changes**: Keep notes on what works and what doesn't
5. **Compare Incrementally**: Don't train all models at once - compare as you go

## Jupyter Notebook Usage

For interactive exploration:

```bash
jupyter notebook notebooks/results_visualization.ipynb
```

This notebook helps you:
- Compare metrics across connectors
- Visualize training curves
- Analyze sample generations
- Create plots for your report

## Final Checklist

Before considering your experiments complete:

- [ ] All three connectors trained for 5 epochs
- [ ] Evaluation metrics computed for each
- [ ] Modality gap analysis completed
- [ ] Sample generations inspected qualitatively
- [ ] Training curves compared
- [ ] Results documented in notebook
- [ ] LoRA pilot experiment completed
- [ ] Plots and figures generated
- [ ] Final report drafted

## Congratulations!

You now have everything you need to successfully complete your multimodal LLM research project. The codebase is production-ready, well-documented, and optimized for your hardware.

**Ready to start?** Go back to Step 1 and let's begin! 🚀

For questions or issues, refer to:
- **USAGE_GUIDE.md** for detailed troubleshooting
- **PROJECT_SUMMARY.md** for technical details
- Code comments and docstrings

Good luck with your research! 🎓
