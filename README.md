# Comparative Analysis of Vision-Language Connector Architectures

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A systematic implementation and comparison of three vision-language connector architectures (Linear, MLP, Cross-Attention) for aligning CLIP vision features with OPT language representations.

> **Key Finding**: Parameter efficiency (examples/parameter) is a better predictor of performance under data constraints than architectural complexity alone. Cross-Attention achieves 51% higher METEOR scores but requires 19× more parameters than Linear connectors.

## 📋 Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Training Details](#training-details)
- [Evaluation Metrics](#evaluation-metrics)
- [Results Analysis](#results-analysis)
- [References](#references)

## 🎯 Overview

This project implements and compares three different connector architectures for multimodal large language models. We train each connector on COCO Captions dataset (5,000 image subset) to study their behavior in data-constrained scenarios.

### What We Built

A complete vision-language system that combines:

- **Vision Encoder**: CLIP ViT-B/32 (frozen, 151M parameters)
- **Connector**: Three architectures - Linear, MLP, Cross-Attention (trainable)
- **Language Model**: OPT-1.3B (frozen, 1.3B parameters)

### Architecture Pipeline

```
Image → CLIP (frozen) → Connector (trainable) → OPT-1.3B (frozen) → Caption
```

Only the connector is trained, making this approach:

- **Data efficient**: Requires fewer training examples
- **Compute efficient**: No need to fine-tune large pretrained models
- **Fast**: Training takes 1-2.5 hours per model

## 📊 Key Results

### Performance on COCO Captions (5,000 training images)

| Model               | Parameters | BLEU-4    | METEOR     | ROUGE-L    | CIDEr    | Examples/Param | Training Time |
| ------------------- | ---------- | --------- | ---------- | ---------- | -------- | -------------- | ------------- |
| **Linear**          | 1.6M       | **1.63%** | 10.84%     | **15.56%** | -        | **3.13**       | 1.2 hrs       |
| **MLP**             | 2.9M       | 1.06%     | 13.45%     | 13.02%     | **0.79** | 1.72           | 1.5 hrs       |
| **Cross-Attention** | 31.0M      | 1.32%     | **16.41%** | 14.58%     | 0.39     | **0.16**       | 2.4 hrs       |

### Main Findings

1. **Semantic Understanding Scales with Complexity**:

   - METEOR scores: 10.84% → 13.45% → 16.41% (+51% improvement)
   - Cross-Attention best captures semantic content despite lower BLEU

2. **Parameter Efficiency Matters**:

   - Linear: 3.13 examples/parameter (well-trained)
   - Cross-Attention: 0.16 examples/parameter (underfitting)
   - Explains why simpler models excel on lexical metrics

3. **Vocabulary Diversity**:

   - Linear: 187 unique words, 5.2 avg caption length
   - MLP: 241 unique words, 5.8 avg caption length
   - Cross-Attention: 312 unique words, 7.4 avg caption length

4. **Trade-off Between Metrics**:
   - BLEU (lexical matching) favors Linear
   - METEOR (semantic similarity) favors Cross-Attention
   - Choice depends on application needs

## 🚀 Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA-compatible GPU or Apple Silicon (MPS)
- 16GB+ RAM recommended
- 50GB disk space for COCO dataset

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/multimodal-connector-comparison.git
cd multimodal-connector-comparison

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data for evaluation metrics
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Requirements

```txt
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
datasets>=2.0.0
Pillow>=9.0.0
numpy<2.0,>=1.24.0
tqdm>=4.65.0
PyYAML>=6.0
nltk>=3.8
rouge-score>=0.1.2
pycocotools>=2.0.6
pyarrow==14.0.1
```

## ⚡ Quick Start

```bash
# Train Linear connector
python scripts/train_connector.py --config config/linear_config.yaml

# Evaluate trained model
python scripts/evaluate.py \
    --checkpoint checkpoints/linear/best.pt \
    --config config/linear_config.yaml

# Train all three models sequentially
bash scripts/train_all.sh
```

## 📁 Project Structure

```
multimodal-connector-comparison/
├── config/                          # Training configurations
│   ├── linear_config.yaml          # Linear connector config
│   ├── mlp_config.yaml             # MLP connector config
│   └── cross_attention_config.yaml # Cross-Attention config
├── src/
│   ├── models/
│   │   ├── connectors.py           # Three connector architectures
│   │   └── multimodal_model.py     # Complete CLIP+Connector+OPT model
│   ├── data/
│   │   ├── dataset.py              # COCO dataset loader
│   │   └── reliable_coco.py        # Stable COCO API wrapper
│   ├── training/
│   │   └── trainer.py              # Training loop implementation
│   └── evaluation/
│       └── metrics.py              # BLEU, METEOR, ROUGE, CIDEr metrics
├── scripts/
│   ├── train_connector.py          # Main training script
│   ├── evaluate.py                 # Evaluation script
│   └── train_all.sh                # Batch training script
├── checkpoints/                     # Saved model checkpoints
├── data/                            # COCO dataset (auto-downloaded)
├── results/                         # Evaluation results and metrics
├── requirements.txt
├── LICENSE
└── README.md
```

## 🎓 Training Details

### Three Connector Architectures

#### 1. Linear Connector (1.6M parameters)

Simple affine transformation from vision to language space:

```python
h_vision = vision_features @ W + b  # 768 → 2048
```

- **Parameters**: 1,574,912
- **Output**: 50 tokens (preserves spatial structure)
- **Best for**: Limited data scenarios (< 5k images)

#### 2. MLP Connector (2.9M parameters)

Two-layer network with GELU activation:

```python
h1 = GELU(vision_features @ W1 + b1)  # 768 → 1024
h_vision = h1 @ W2 + b2               # 1024 → 2048
```

- **Parameters**: 2,885,632
- **Hidden dimension**: 1024
- **Best for**: Balanced scenarios (5k-20k images)

#### 3. Cross-Attention Connector (31M parameters)

Multi-head attention with learnable queries:

```python
v_proj = vision_features @ W_proj                    # Project to 2048-dim
queries = LearnableQueries(32, 2048)                 # 32 learnable tokens
attention = MultiHeadAttention(queries, v_proj, v_proj)  # 8 heads
h_vision = FFN(LayerNorm(queries + attention))
```

- **Parameters**: 31,022,080
- **Components**: Attention (17M) + FFN (12.6M) + Projections (1.6M)
- **Output**: 32 tokens (fixed, learned)
- **Best for**: Large datasets (50k+ images)

### Training Configuration

**Dataset**:

- Training: 5,000 images from COCO Captions 2017
- Validation: 500 images
- Auto-downloads on first run (~20GB)

**Hyperparameters**:

- Optimizer: AdamW (weight decay 0.01)
- Learning rate: 1e-4 (Linear, MLP), 5e-5 (Cross-Attention)
- Batch size: 4 with 8 gradient accumulation steps (effective batch: 32)
- Epochs: 5 (Linear, MLP), 3 (Cross-Attention)
- Warmup: 10-15% of total steps
- Gradient clipping: max norm 1.0

**Hardware Used**:

- Apple M4 with MPS backend
- Training times: 1.2hrs (Linear), 1.5hrs (MLP), 2.4hrs (Cross-Attention)
- Memory: 4.5-6.8GB

### Custom Training

Edit configuration files to adjust training:

```yaml
# config/linear_config.yaml
vision_model: "openai/clip-vit-base-patch32"
language_model: "facebook/opt-1.3b"
connector_type: "linear"

train_subset_size: 5000 # Adjust based on your data
val_subset_size: 500
num_epochs: 5
batch_size: 4
learning_rate: 0.0001
```

## 📏 Evaluation Metrics

We evaluate using standard image captioning metrics:

### Lexical Metrics (Word Matching)

- **BLEU-1 to BLEU-4**: N-gram precision between generated and reference captions
- **ROUGE-L**: Longest common subsequence matching
- **CIDEr**: Consensus-based metric weighted by TF-IDF

### Semantic Metrics (Meaning)

- **METEOR**: Accounts for synonyms and stemming, better captures semantic similarity

## 📈 Results Analysis

### 1. BLEU-METEOR Divergence

We observed an interesting split between lexical and semantic metrics:

**Why does Linear win on BLEU but lose on METEOR?**

- Linear generates conservative, common phrases ("a dog", "a person")
- These match reference statistics better (higher BLEU)
- But lack semantic detail (lower METEOR)

**Why does Cross-Attention lose on BLEU but win on METEOR?**

- Uses diverse vocabulary (312 words vs 187 for Linear)
- Generates detailed descriptions with paraphrasing
- Better semantic accuracy but different wording (lower BLEU, higher METEOR)

### 2. Parameter Efficiency Analysis

**Key Metric**: Examples per parameter

| Model     | Parameters | Training Examples | Examples/Param | Status                |
| --------- | ---------- | ----------------- | -------------- | --------------------- |
| Linear    | 1.6M       | 5,000             | 3.13           | Well-trained ✅       |
| MLP       | 2.9M       | 5,000             | 1.72           | Adequately trained ✅ |
| Cross-Att | 31.0M      | 5,000             | 0.16           | Underfitting ⚠️       |

**Estimated Optimal Dataset Sizes**:

- Linear: ~5k images (current - optimal)
- MLP: ~9k images (1.8× current)
- Cross-Attention: ~93k images (18.6× current - would need full COCO)

### 3. Qualitative Examples

**Image**: Person moving hay to elephant in truck

- **Linear**: "A car driving down the road" ❌
- **MLP**: "A truck on the side of the road" ⚠️
- **Cross-Attention**: "An elephant standing next to a truck" ✅

**Image**: Dog playing with ball in park

- **Linear**: "A dog in the grass" ⚠️
- **MLP**: "A dog with a ball" ⚠️
- **Cross-Attention**: "A dog playing in a grassy field" ✅

### 4. Computational Efficiency

| Model     | Time/Epoch | Total Time | Memory | Throughput |
| --------- | ---------- | ---------- | ------ | ---------- |
| Linear    | 24 min     | 1.2 hrs    | 4.5 GB | 3.47 it/s  |
| MLP       | 26 min     | 1.5 hrs    | 5.2 GB | 3.21 it/s  |
| Cross-Att | 48 min     | 2.4 hrs    | 6.8 GB | 1.74 it/s  |

## 💡 Usage Recommendations

### Choose Linear if:

- You have < 5k training images
- Fast training is important
- Lexical accuracy (BLEU) is the priority
- Limited computational resources

### Choose MLP if:

- You have 5-20k training images
- Want balanced performance
- Need some semantic understanding
- Moderate computational resources

### Choose Cross-Attention if:

- You have 50k+ training images
- Semantic accuracy (METEOR) is critical
- Retrieval/matching tasks where paraphrasing is acceptable
- Have sufficient computational resources

## 🔧 Advanced Usage

### Training on Your Own Dataset

```python
from src.data.dataset import COCOCaptionDataset

# Adapt the dataset class for your data
dataset = YourDataset(
    image_paths=your_images,
    captions=your_captions,
    image_processor=clip_processor,
    tokenizer=opt_tokenizer
)
```

### Multi-GPU Training

```bash
# Use DataParallel
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_connector.py --config config/linear_config.yaml

# Or DistributedDataParallel
python -m torch.distributed.launch --nproc_per_node=4 scripts/train_connector.py
```

### Reducing Memory Usage

```yaml
# config/linear_config.yaml
batch_size: 2 # Reduce from 4
gradient_accumulation_steps: 16 # Increase from 8
```

## 🐛 Troubleshooting

### CUDA Out of Memory

```yaml
# Reduce batch size in config
batch_size: 2
gradient_accumulation_steps: 16
```

### COCO Dataset Download Issues

```bash
# Manual download
cd data/coco
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

# Extract
unzip train2017.zip
unzip val2017.zip
unzip annotations_trainval2017.zip
```

### Import Errors

```bash
# Add project root to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### MPS Backend Issues (Apple Silicon)

```python
# In your code, check MPS availability
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

## 📚 References

This project builds upon several key works in vision-language modeling:

### Foundation Models

1. **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021

   - Vision encoder used in our project

2. **OPT**: Zhang et al., "OPT: Open Pre-trained Transformer Language Models", 2022
   - Language model used in our project

### Vision-Language Models

3. **LLaVA**: Liu et al., "Visual Instruction Tuning", NeurIPS 2023

   - Pioneered simple linear projection approach

4. **BLIP-2**: Li et al., "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models", ICML 2023

   - Q-Former architecture inspiration

5. **Flamingo**: Alayrac et al., "Flamingo: A Visual Language Model for Few-Shot Learning", NeurIPS 2022

   - Perceiver-style resampling inspiration

6. **VILA**: Lin et al., "VILA: On Pre-training for Visual Language Models", CVPR 2024

   - Recent work on VLM pretraining

7. **Honeybee**: Cha et al., "Honeybee: Locality-enhanced Projector for Multimodal LLM", CVPR 2024

   - Cross-attention connector design

8. **Prismatic**: Karamcheti et al., "Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models", ICML 2024

   - VLM design space analysis

9. **MM1**: McKinzie et al., "MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training", 2024

   - Multimodal LLM pretraining insights

10. **Qwen-VL**: Bai et al., "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond", 2023
    - Versatile vision-language model

### Dataset

11. **COCO**: Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014
    - Dataset used for training and evaluation

### Evaluation Metrics

12. **BLEU**: Papineni et al., "BLEU: A Method for Automatic Evaluation of Machine Translation", ACL 2002

13. **METEOR**: Banerjee & Lavie, "METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments", ACL 2005

14. **ROUGE**: Lin, "ROUGE: A Package for Automatic Evaluation of Summaries", ACL 2004

15. **CIDEr**: Vedantam et al., "CIDEr: Consensus-based Image Description Evaluation", CVPR 2015

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Additional connector architectures (LoRA, adapters, etc.)
- Support for other vision encoders (DINOv2, SigLIP, EVA-CLIP)
- Support for other language models (Llama, Mistral, Phi)
- Efficient attention variants (sparse, low-rank factorization)
- Attention visualization tools
- Multi-GPU distributed training
- Docker containerization

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the repository maintainer.

## 📜 License

This project is licensed under the GNU Public License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Microsoft Research for the COCO dataset
- Hugging Face for the Transformers library
- PyTorch team for the deep learning framework
- Open-source AI community for pretrained models

---

⭐ **If you find this project useful, please consider starring the repository!**
