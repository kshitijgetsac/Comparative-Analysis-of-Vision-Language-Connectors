"""
Check if all required dependencies are installed correctly.
Run this after installing requirements.txt to verify your setup.
"""

import sys
from importlib import import_module

# Required packages
REQUIRED_PACKAGES = {
    'torch': 'PyTorch',
    'torchvision': 'TorchVision',
    'transformers': 'HuggingFace Transformers',
    'datasets': 'HuggingFace Datasets',
    'PIL': 'Pillow',
    'numpy': 'NumPy',
    'scipy': 'SciPy',
    'yaml': 'PyYAML',
    'tqdm': 'tqdm',
    'matplotlib': 'Matplotlib',
    'seaborn': 'Seaborn',
    'sklearn': 'Scikit-learn',
    'pandas': 'Pandas',
    'nltk': 'NLTK',
    'pycocotools': 'COCO Tools',
    'accelerate': 'Accelerate',
    'peft': 'PEFT',
    'einops': 'Einops',
    'tensorboard': 'TensorBoard',
}

def check_package(package_name, display_name):
    """Check if a package is installed."""
    try:
        module = import_module(package_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✅ {display_name:30s} - version {version}")
        return True
    except ImportError:
        print(f"❌ {display_name:30s} - NOT INSTALLED")
        return False

def check_pytorch_backend():
    """Check available PyTorch backends."""
    import torch
    
    print("\nPyTorch Backend Status:")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU devices: {torch.cuda.device_count()}")
    
    print(f"  MPS available: {torch.backends.mps.is_available()}")
    if torch.backends.mps.is_available():
        print(f"  MPS built: {torch.backends.mps.is_built()}")

def check_nltk_data():
    """Check if NLTK data is downloaded."""
    import nltk
    
    print("\nNLTK Data Status:")
    try:
        nltk.data.find('tokenizers/punkt')
        print("  ✅ punkt tokenizer")
    except LookupError:
        print("  ❌ punkt tokenizer - run: nltk.download('punkt')")
    
    try:
        nltk.data.find('corpora/wordnet')
        print("  ✅ wordnet corpus")
    except LookupError:
        print("  ❌ wordnet corpus - run: nltk.download('wordnet')")

def main():
    print("="*60)
    print("Multimodal LLM Project - Dependency Check")
    print("="*60)
    print()
    
    print("Checking required packages:")
    print("-"*60)
    
    all_installed = True
    for package, display_name in REQUIRED_PACKAGES.items():
        if not check_package(package, display_name):
            all_installed = False
    
    print()
    
    # Check PyTorch backend
    if 'torch' in sys.modules:
        check_pytorch_backend()
    
    # Check NLTK data
    if 'nltk' in sys.modules:
        check_nltk_data()
    
    print()
    print("="*60)
    
    if all_installed:
        print("✅ All required packages are installed!")
        print("\nYou're ready to start training. Run:")
        print("  bash quick_start.sh")
        print("or:")
        print("  python scripts/precompute_features.py")
    else:
        print("❌ Some packages are missing. Please install them:")
        print("  pip install -r requirements.txt")
    
    print("="*60)

if __name__ == "__main__":
    main()
