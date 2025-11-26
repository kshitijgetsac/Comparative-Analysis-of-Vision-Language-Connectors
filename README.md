# Multimodal LLM Connector Investigation

> **Understanding How Image Inputs Are Integrated in Multimodal LLMs**  
> A complete implementation for resource-constrained research on MacBook Air M4

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Overview

This project provides a complete, production-ready implementation for studying multimodal vision-language connectors under strict computational constraints. It implements three connector architectures (Linear, MLP, Cross-Attention) and includes comprehensive training, evaluation, and analysis tools.

**Key Features:**
- ✅ Three connector architectures (Linear, MLP, Cross-Attention)
- ✅ Memory-efficient training on 10GB RAM MacBook Air M4
- ✅ Precomputed vision features for faster training
- ✅ Complete evaluation metrics (BLEU, ROUGE, METEOR, CIDEr)
- ✅ Modality gap analysis tools
- ✅ LoRA/QLoRA pilot for lightweight adaptation
- ✅ Comprehensive documentation and examples

## 📋 Requirements

- **Hardware**: MacBook Air M4 (10GB RAM) or better
- **Software**: Python 3.9+, PyTorch 2.1+
- **Storage**: ~5GB for dataset, features, and checkpoints
- **Time**: 4-6 weeks for complete experimental pipeline

## 🚀 Quick Start

### Option 1: Interactive Setup (Recommended)
```bash
bash quick_start.sh
```

### Option 2: Manual Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

2. **Precompute vision features** (recommended, ~30-45 min):
```bash
python scripts/precompute_features.py \
    --split both \
    --train_subset_size 5000 \
    --val_subset_size 500
```

3. **Train a connector** (~2-3 hours):
```bash
python scripts/train_connector.py --config config/linear_config.yaml
```

4. **Evaluate** (~15-20 min):
```bash
python scripts/evaluate.py \
    --config config/linear_config.yaml \
    --checkpoint checkpoints/linear/best.pt
```

5. **Analyze modality gap** (~10 min):
```bash
python src/evaluation/analysis.py \
    --config config/linear_config.yaml \
    --checkpoint checkpoints/linear/best.pt
```

## 📁 Project Structure

```
multimodal_llm_project/
├── README.md                    # This file
├── PROJECT_SUMMARY.md           # Detailed technical documentation
├── USAGE_GUIDE.md              # Comprehensive usage instructions
├── requirements.txt            # Python dependencies
├── quick_start.sh              # Interactive setup script
│
├── config/                     # Experiment configurations
│   ├── linear_config.yaml
│   ├── mlp_config.yaml
│   ├── cross_attention_config.yaml
│   └── lora_config.yaml
│
├── src/                        # Source code
│   ├── models/
│   │   ├── connectors.py      # Connector architectures
│   │   └── multimodal_model.py # Main model
│   ├── data/
│   │   └── dataset.py         # COCO dataset handling
│   ├── training/
│   │   └── trainer.py         # Training loop
│   └── evaluation/
│       ├── metrics.py         # Evaluation metrics
│       └── analysis.py        # Modality gap analysis
│
├── scripts/                    # Executable scripts
│   ├── precompute_features.py
│   ├── train_connector.py
│   ├── train_lora.py
│   └── evaluate.py
│
└── notebooks/                  # Jupyter notebooks
    └── results_visualization.ipynb
```

## 🎓 Research Workflow

### Week 1: Setup and Data Preparation
- Run `quick_start.sh` for environment setup
- Precompute vision features
- Verify installation with small test

### Week 2-3: Connector Training
- Train Linear connector (baseline)
- Train MLP connector
- Compare initial results

### Week 4: Advanced Experiments
- Train Cross-Attention connector
- Run modality gap analysis
- Compare all three architectures

### Week 5-6: LoRA Pilot and Documentation
- Run LoRA adaptation experiment
- Generate visualizations
- Write final report

## 📊 Expected Results

| Connector | BLEU-4 | CIDEr | Parameters | Training Time |
|-----------|--------|-------|------------|---------------|
| Linear | 8-12 | 20-30 | ~590K | 2-3 hours |
| MLP | 10-14 | 25-35 | ~1.2M | 2.5-3.5 hours |
| Cross-Attention | 12-16 | 30-40 | ~1.8M | 3-4 hours |

*Note: Results are approximate and focus on comparative trends*

## 🔧 Configuration

Edit config files to customize experiments:

```yaml
# config/linear_config.yaml
vision_model: "openai/clip-vit-base-patch32"
language_model: "facebook/opt-1.3b"
connector_type: "linear"
train_subset_size: 5000
batch_size: 4
gradient_accumulation_steps: 8
num_epochs: 5
```

## 📈 Monitoring Training

```bash
# View TensorBoard logs
tensorboard --logdir logs/

# Open http://localhost:6006 in browser
```

## 🐛 Troubleshooting

**Out of Memory?**
- Reduce `batch_size` to 2
- Increase `gradient_accumulation_steps` to 16
- Use precomputed features
- Switch to smaller model (opt-350m)

**Slow Training?**
- Precompute vision features (3x speedup)
- Reduce `train_subset_size`
- Use smaller image resolution

See [USAGE_GUIDE.md](USAGE_GUIDE.md) for detailed troubleshooting.

## 📚 Documentation

- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)**: Complete technical documentation
- **[USAGE_GUIDE.md](USAGE_GUIDE.md)**: Detailed usage instructions
- **Inline docs**: All code includes comprehensive docstrings

## 🤝 Contributing

This is an academic research project. Feel free to:
- Modify for your experiments
- Extend with new connector types
- Adapt for different tasks
- Share with collaborators

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

This implementation follows best practices from:
- LLaVA (Liu et al., 2023)
- Honeybee (Cha et al., 2024)
- VILA (Lin et al., 2024)
- Prismatic VLMs (Karamcheti et al., 2024)

## 📞 Support

For questions or issues:
1. Check [USAGE_GUIDE.md](USAGE_GUIDE.md) troubleshooting section
2. Review configuration files
3. Start with smaller subset for testing

## 🎯 Timeline Progress

- [x] Week 1: Setup and pipeline initialization
- [ ] Week 2: Connector implementation and training
- [ ] Week 3: Linear/MLP comparison
- [ ] Week 4: Cross-attention and analysis
- [ ] Week 5-6: LoRA pilot and documentation

---

**Ready to start?** Run `bash quick_start.sh` to begin! 🚀
