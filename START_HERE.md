# 🚀 CORRECTED QUICK START - Ready to Run!

## ⚡ THE RIGHT COMMANDS (Copy-Paste These)

### **Step 1: Navigate to Project**
```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
```

### **Step 2: Set PYTHONPATH (Important!)**
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### **Step 3: Check Requirements (2 min)**
```bash
python check_requirements.py
```

### **Step 4: Precompute Features (30-45 min, ONE TIME)**
```bash
python scripts/precompute_features.py \
    --split both \
    --train_subset_size 5000 \
    --val_subset_size 500 \
    --batch_size 8 \
    --device mps
```

**What this does:**
- Processes 5,000 training images
- Processes 500 validation images  
- Saves features to `cache/features/`
- Uses Apple Silicon (MPS) acceleration

**Wait for this to finish before training!**

### **Step 5: Train Linear Connector (2-3 hours)**
```bash
python scripts/train_connector.py --config config/linear_config.yaml
```

---

## 📝 Complete Command Reference

### Precompute Features (Run ONCE at the start)

```bash
# Basic (5000 train, 500 val)
python scripts/precompute_features.py --split both

# Smaller dataset (faster, for testing)
python scripts/precompute_features.py \
    --split both \
    --train_subset_size 1000 \
    --val_subset_size 100

# Full dataset (takes longer)
python scripts/precompute_features.py \
    --split both \
    --train_subset_size 10000 \
    --val_subset_size 1000

# If MPS not working, use CPU
python scripts/precompute_features.py \
    --split both \
    --device cpu
```

### Train Each Connector

```bash
# Linear (START HERE - fastest)
python scripts/train_connector.py --config config/linear_config.yaml

# MLP (after Linear finishes)
python scripts/train_connector.py --config config/mlp_config.yaml

# Cross-Attention (after MLP finishes)
python scripts/train_connector.py --config config/cross_attention_config.yaml

# LoRA (optional)
python scripts/train_lora.py --config config/lora_config.yaml
```

### Evaluate

```bash
# Evaluate Linear
python scripts/evaluate.py \
    --checkpoint checkpoints/linear_connector_best.pt \
    --config config/linear_config.yaml

# Evaluate MLP
python scripts/evaluate.py \
    --checkpoint checkpoints/mlp_connector_best.pt \
    --config config/mlp_config.yaml

# Evaluate Cross-Attention
python scripts/evaluate.py \
    --checkpoint checkpoints/cross_attention_best.pt \
    --config config/cross_attention_config.yaml
```

---

## 🔥 ONE-LINER SEQUENCES (For Copy-Paste)

### Full Pipeline - Linear Connector

```bash
# All in one - Linear connector
export PYTHONPATH="${PYTHONPATH}:$(pwd)" && \
python scripts/precompute_features.py --split both && \
python scripts/train_connector.py --config config/linear_config.yaml && \
python scripts/evaluate.py --checkpoint checkpoints/linear_connector_best.pt --config config/linear_config.yaml
```

### Full Pipeline - All Three Connectors

```bash
# Precompute once
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/precompute_features.py --split both

# Train all three (can run overnight)
python scripts/train_connector.py --config config/linear_config.yaml && \
python scripts/train_connector.py --config config/mlp_config.yaml && \
python scripts/train_connector.py --config config/cross_attention_config.yaml

# Evaluate all three
python scripts/evaluate.py --checkpoint checkpoints/linear_connector_best.pt --config config/linear_config.yaml
python scripts/evaluate.py --checkpoint checkpoints/mlp_connector_best.pt --config config/mlp_config.yaml
python scripts/evaluate.py --checkpoint checkpoints/cross_attention_best.pt --config config/cross_attention_config.yaml
```

---

## 🌙 Run Training Overnight (Recommended)

```bash
# Start training in background with logging
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Linear connector (overnight)
nohup python scripts/train_connector.py --config config/linear_config.yaml > linear_training.log 2>&1 &

# Check progress
tail -f linear_training.log

# Check if it's running
ps aux | grep train_connector

# Stop if needed
kill -9 $(ps aux | grep train_connector | grep -v grep | awk '{print $2}')
```

---

## ⚙️ Configuration Options

### Precompute Features Options

```bash
--split {train,validation,both}      # Which split to process
--train_subset_size N                # Number of train samples (default: 5000)
--val_subset_size N                  # Number of val samples (default: 500)
--batch_size N                       # Batch size (default: 8)
--device {mps,cuda,cpu}              # Device to use (default: mps)
--output_dir PATH                    # Where to save features
--vision_model MODEL                 # CLIP model (default: openai/clip-vit-base-patch32)
```

### Training Options (in YAML configs)

Edit `config/linear_config.yaml` (or other configs):

```yaml
# To train faster (reduce quality):
epochs: 3                   # Instead of 5
train_samples: 3000         # Instead of 5000

# To reduce memory:
batch_size: 2               # Instead of 4
gradient_accumulation: 16   # Instead of 8

# To change learning rate:
learning_rate: 5e-5         # Instead of 1e-4
```

---

## 🐛 Troubleshooting

### Issue: "No module named 'src'"

**Solution:**
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```
Run this every time you open a new terminal, OR add it to `~/.zshrc`

### Issue: "MPS not available"

**Solution:**
```bash
# Use CPU instead
python scripts/precompute_features.py --split both --device cpu
```

### Issue: Out of Memory

**Solution 1 - Reduce precompute batch size:**
```bash
python scripts/precompute_features.py --split both --batch_size 4
```

**Solution 2 - Reduce training batch size:**
Edit config file:
```yaml
batch_size: 2
gradient_accumulation: 16
```

### Issue: "Dataset not found"

**Solution:**
First run will download COCO (~13GB). Be patient! Or pre-download:
```bash
# COCO will auto-download to ~/.cache/huggingface/datasets/
# Just let it download on first run
```

### Issue: Training too slow

**Expected times:**
- Precompute: 30-45 min (with MPS), 1-2 hours (CPU)
- Linear: 2-3 hours (with MPS), 5-6 hours (CPU)
- MLP: 2.5-3.5 hours (with MPS), 6-8 hours (CPU)
- Cross-Attention: 3-4 hours (with MPS), 8-10 hours (CPU)

---

## ✅ Step-by-Step Checklist

- [ ] Navigate to project directory
- [ ] Set PYTHONPATH: `export PYTHONPATH="${PYTHONPATH}:$(pwd)"`
- [ ] Check requirements: `python check_requirements.py`
- [ ] Precompute features: `python scripts/precompute_features.py --split both`
- [ ] Train Linear: `python scripts/train_connector.py --config config/linear_config.yaml`
- [ ] Evaluate Linear: `python scripts/evaluate.py --checkpoint ... --config ...`
- [ ] Train MLP: `python scripts/train_connector.py --config config/mlp_config.yaml`
- [ ] Evaluate MLP
- [ ] Train Cross-Attention: `python scripts/train_connector.py --config config/cross_attention_config.yaml`
- [ ] Evaluate Cross-Attention
- [ ] Generate analysis/visualizations
- [ ] Write report

---

## 📊 What to Expect

### After Precompute:
```
cache/features/
├── train/
│   ├── features_0.pt
│   ├── features_1.pt
│   └── ... (5000 files)
└── validation/
    ├── features_0.pt
    └── ... (500 files)
```

### After Training:
```
checkpoints/
├── linear_connector_best.pt
├── linear_connector_latest.pt
├── mlp_connector_best.pt
└── cross_attention_best.pt

runs/
└── tensorboard logs
```

### After Evaluation:
```
evaluation_results/
├── linear_connector_metrics.json
├── linear_connector_examples.json
├── mlp_connector_metrics.json
└── cross_attention_metrics.json
```

---

## 🎯 Quick Test (5 minutes)

Want to test everything works before full training?

```bash
# 1. Tiny precompute (100 samples)
python scripts/precompute_features.py \
    --split both \
    --train_subset_size 100 \
    --val_subset_size 20

# 2. Edit config for fast test
# Edit config/linear_config.yaml:
#   train_samples: 100
#   epochs: 1

# 3. Quick train (5-10 min)
python scripts/train_connector.py --config config/linear_config.yaml

# If this works, scale up to full dataset!
```

---

## 🚀 READY TO START!

Copy and paste these commands one by one:

```bash
# 1. Go to project
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project

# 2. Set path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 3. Check everything
python check_requirements.py

# 4. Precompute (30-45 min - grab coffee!)
python scripts/precompute_features.py --split both

# 5. Train Linear (2-3 hours - run overnight!)
python scripts/train_connector.py --config config/linear_config.yaml
```

**You're all set!** 🎉
