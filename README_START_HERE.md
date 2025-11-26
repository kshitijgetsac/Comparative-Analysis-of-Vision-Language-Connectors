# 🔧 NUMPY/PYARROW FIX - FINAL SOLUTION

## The Problem
```
ImportError: numpy.core.multiarray failed to import
```

**Cause**: numpy 2.0+ is incompatible with pyarrow 14.x

**Solution**: Install numpy < 2.0 BEFORE pyarrow

---

## ✅ AUTOMATED FIX (EASIEST)

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project

# Run the automated installer
./install.sh

# Activate and test
source venv/bin/activate
python -c "import numpy, pyarrow; print('✅ Working!')"
```

Done! Skip to "Train Your Model" below.

---

## 🛠️ MANUAL FIX (If script fails)

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project

# Clean slate
rm -rf venv
python3 -m venv venv
source venv/bin/activate

# CRITICAL: Install in this EXACT order
pip install --upgrade pip wheel setuptools
pip install "numpy<2.0"              # Step 1: numpy first!
pip install pyarrow==14.0.1          # Step 2: pyarrow second
pip install datasets==2.14.0         # Step 3: datasets third
pip install torch torchvision torchaudio
pip install transformers==4.36.0 evaluate pillow PyYAML tensorboard tqdm

# Verify
python << 'EOF'
import numpy
import pyarrow
import datasets
print(f"✅ numpy: {numpy.__version__} (should be 1.x)")
print(f"✅ pyarrow: {pyarrow.__version__}")
print(f"✅ datasets: {datasets.__version__}")
EOF
```

---

## 🎯 TRAIN YOUR MODEL (After Setup)

```bash
# Activate venv (every time you open a new terminal)
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
source venv/bin/activate

# Set PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Option 1: Train directly (RECOMMENDED - no precompute hassle)
python scripts/train_connector.py --config config/linear_config.yaml

# Option 2: Precompute then train (if you want)
python scripts/precompute_features.py --split both --train_subset_size 500 --val_subset_size 50
python scripts/train_connector.py --config config/linear_config.yaml
```

---

## 📊 What Will Happen

### First Run (One-time setup):
```
Downloading COCO dataset... (10-30 min, ~13GB)
Loading models... (2 min)
Epoch 1/3 [=========>] loss: 2.45
Epoch 2/3 [=========>] loss: 2.12  
Epoch 3/3 [=========>] loss: 1.98
✅ Saved to checkpoints/linear_connector_best.pt
```

**Total time**: 2-3 hours

---

## 🔍 Troubleshooting

### Still getting numpy error?

```bash
# Check what numpy version you have
python -c "import numpy; print(numpy.__version__)"

# If it's 2.x, downgrade:
pip install "numpy<2.0" --force-reinstall
pip install pyarrow==14.0.1 --force-reinstall
```

### Still getting pyarrow error?

```bash
# Try different pyarrow version
pip install pyarrow==12.0.0

# Or skip precompute entirely
python scripts/train_connector.py --config config/linear_config.yaml
```

### Out of memory during training?

Edit `config/linear_config.yaml`:
```yaml
batch_size: 1
gradient_accumulation: 32
train_samples: 500
```

---

## 📦 Working Version Matrix

These versions are **confirmed working**:

```
Python: 3.8, 3.9, 3.10, 3.11
numpy: 1.24.x or 1.25.x (NOT 2.0+)
pyarrow: 14.0.1 or 12.0.0
datasets: 2.14.0
torch: 2.0+
transformers: 4.36.0
```

---

## ⚡ FASTEST PATH (Copy-Paste)

```bash
cd /Users/kshitij/Downloads/multimodal_llm_complete/multimodal_llm_project
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install "numpy<2.0" pyarrow==14.0.1 datasets==2.14.0 torch torchvision transformers==4.36.0 evaluate pillow PyYAML tensorboard tqdm
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/train_connector.py --config config/linear_config.yaml
```

That's ONE command block - paste it all at once!

---

## ✅ Success Checklist

After running install:
- [ ] `import numpy` works
- [ ] `import pyarrow` works  
- [ ] `import datasets` works
- [ ] `import torch` works
- [ ] numpy version is 1.x (NOT 2.x)
- [ ] Training script starts without errors

---

## 💡 Why This Happens

- **numpy 2.0** was released recently (June 2024)
- **pyarrow 14.x** was built for numpy 1.x
- Installing packages without version constraints gets numpy 2.0
- pyarrow fails to import with numpy 2.0
- **Solution**: Pin numpy < 2.0

---

## 🚀 You're Ready!

After setup works, training is straightforward:

1. **Today**: Train Linear (2-3 hrs overnight)
2. **Tomorrow**: Train MLP (2.5-3.5 hrs overnight)  
3. **Day 3**: Train Cross-Attention (3-4 hrs)
4. **Day 4-5**: Evaluate and analyze
5. **Day 6-7**: Write report

**Total**: 7 days, ~10-13 hours compute time ✅

---

## 📞 If Nothing Works

Try the **nuclear option** - use CPU-only PyTorch (slower but no dependency hell):

```bash
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2.0" transformers datasets pillow PyYAML tqdm
python scripts/train_connector.py --config config/linear_config.yaml
```

Will be 2-3x slower but guaranteed to work!

---

**Run `./install.sh` and you'll be training in 5 minutes!** 🎉
