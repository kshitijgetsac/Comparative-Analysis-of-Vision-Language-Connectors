# 🚨 ULTIMATE FIX - Dependency Hell Solved

## The Problem
```
AttributeError: module 'pyarrow' has no attribute 'PyExtensionType'
```

This is a **version conflict** between `pyarrow` and `datasets` libraries.

---

## ✅ SOLUTION 1: Fresh Virtual Environment (BEST)

This fixes ALL dependency issues:

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project

# Run the fresh setup script
./fresh_setup.sh

# That's it! Everything will be installed correctly.
```

**OR manually:**

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project

# Create fresh venv
python3 -m venv venv
source venv/bin/activate

# Install compatible versions
pip install --upgrade pip
pip install pyarrow==14.0.1
pip install datasets==2.14.0
pip install torch torchvision transformers==4.36.0
pip install evaluate pillow PyYAML tensorboard tqdm

# Set path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Now run
python scripts/train_connector.py --config config/linear_config.yaml
```

---

## ✅ SOLUTION 2: Fix Current Environment

```bash
# Uninstall conflicting packages
pip uninstall -y datasets pyarrow

# Reinstall compatible versions
pip install pyarrow==14.0.1 datasets==2.14.0

# Try again
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/precompute_features.py --split both --train_subset_size 500
```

---

## ✅ SOLUTION 3: Skip ALL Precompute (FASTEST)

Just train directly without precomputing:

### Edit `config/linear_config.yaml`:

```yaml
# Change these lines:
use_precomputed_features: false   # Don't use cache
batch_size: 2                     # Smaller for RAM
train_samples: 1000               # Smaller dataset
val_samples: 100
epochs: 3                         # Faster
```

### Run training:

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/train_connector.py --config config/linear_config.yaml
```

**This will work!** It downloads and processes images on-the-fly during training.

---

## 🎯 RECOMMENDED: Do This RIGHT NOW

### **Option A: Fresh Start (Cleanest)**

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
./fresh_setup.sh
source venv/bin/activate
python scripts/train_connector.py --config config/linear_config.yaml
```

### **Option B: Quick Fix (If option A fails)**

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project

# Fix versions
pip install pyarrow==14.0.1 datasets==2.14.0 transformers==4.36.0

# Skip precompute, train directly
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/train_connector.py --config config/linear_config.yaml
```

---

## 📋 Compatible Version Matrix

These versions work together:

```
Python: 3.8-3.11
torch: 2.0.0+
transformers: 4.36.0
datasets: 2.14.0
pyarrow: 14.0.1
```

**Don't mix different versions!**

---

## 🔍 Verify Your Setup

After installing, test:

```bash
python << 'EOF'
import torch
import transformers
import datasets
import pyarrow

print(f"✓ PyTorch: {torch.__version__}")
print(f"✓ Transformers: {transformers.__version__}")
print(f"✓ Datasets: {datasets.__version__}")
print(f"✓ PyArrow: {pyarrow.__version__}")

# Test if MPS works (Apple Silicon)
if torch.backends.mps.is_available():
    print("✓ MPS (Apple Silicon) available")
else:
    print("⚠ MPS not available, will use CPU")
EOF
```

Expected output:
```
✓ PyTorch: 2.x.x
✓ Transformers: 4.36.0
✓ Datasets: 2.14.0
✓ PyArrow: 14.0.1
✓ MPS (Apple Silicon) available
```

---

## 🚀 Your Next Steps

### 1. **Fix Dependencies (Choose one):**

**A. Fresh venv (best):**
```bash
./fresh_setup.sh
source venv/bin/activate
```

**B. Fix current env:**
```bash
pip install pyarrow==14.0.1 datasets==2.14.0 transformers==4.36.0
```

### 2. **Train Without Precompute:**

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/train_connector.py --config config/linear_config.yaml
```

This will:
- Download COCO dataset automatically (~13GB, first time only)
- Train Linear connector (~2-3 hours)
- Save checkpoint to `checkpoints/linear_connector_best.pt`

### 3. **Monitor Progress:**

```bash
# In another terminal
tensorboard --logdir runs/
# Open http://localhost:6006
```

---

## 📊 What to Expect

### First Run:
- Dataset download: 10-30 min (one time)
- Training epoch: 30-40 min per epoch
- Total: 2-3 hours for Linear connector

### Output:
```
Epoch 1/3: 100%|████| loss=2.34, lr=1e-4
Epoch 2/3: 100%|████| loss=2.12, lr=8e-5
Epoch 3/3: 100%|████| loss=1.98, lr=5e-5
✓ Best model saved to checkpoints/linear_connector_best.pt
```

---

## ⚠️ If You Still Have Issues

### Issue: "Out of memory"
```yaml
# Edit config:
batch_size: 1
gradient_accumulation: 32
```

### Issue: "Dataset download fails"
```bash
# Use a smaller alternative dataset
# Edit src/data/dataset.py line 64:
self.dataset = load_dataset("nlphuji/flickr30k", split=hf_split)
```

### Issue: "MPS not available"
```yaml
# Edit config:
device: cpu  # Will be slower but works
```

---

## 💡 Pro Tips

1. **Use fresh venv**: Avoids ALL conflicts
2. **Skip precompute**: Train directly for small datasets
3. **Start small**: Use `train_samples: 1000` for testing
4. **Run overnight**: Training takes 2-3 hours
5. **Monitor with tensorboard**: Watch loss curves in real-time

---

## ✅ Final Checklist

- [ ] Download updated project files
- [ ] Run `./fresh_setup.sh` OR fix versions manually
- [ ] Activate venv: `source venv/bin/activate`
- [ ] Set PYTHONPATH: `export PYTHONPATH="${PYTHONPATH}:$(pwd)"`
- [ ] Edit config to disable precompute if needed
- [ ] Run training: `python scripts/train_connector.py --config config/linear_config.yaml`
- [ ] Wait 2-3 hours
- [ ] Check results in `checkpoints/`

---

## 🎉 You're Almost There!

The setup issues are the hardest part. Once dependencies are right, training just works!

**Try the fresh_setup.sh script first** - it handles everything automatically.

---

**Run this ONE command to fix everything:**

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project && ./fresh_setup.sh && source venv/bin/activate && python scripts/train_connector.py --config config/linear_config.yaml
```

That's it! 🚀
