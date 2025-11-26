"""
Precompute vision features to save memory and computation during training.

This script:
1. Loads the vision encoder
2. Processes all images in the dataset
3. Saves extracted features to disk
"""

import torch
from torch.utils.data import DataLoader
from transformers import CLIPVisionModel, CLIPImageProcessor
from tqdm import tqdm
import pickle
import argparse
from pathlib import Path
import numpy as np
import sys
import os

# Add parent directory to path to allow imports
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

from src.data.dataset import COCOCaptionDataset


def precompute_features(
    split: str,
    vision_model_name: str,
    output_dir: str,
    subset_size: int = None,
    batch_size: int = 8,
    device: str = "mps"
):
    """
    Precompute vision features for a dataset split.
    
    Args:
        split: 'train' or 'validation'
        vision_model_name: HuggingFace vision model identifier
        output_dir: Directory to save features
        subset_size: Number of samples to process (None for all)
        batch_size: Batch size for processing
        device: Device to use
    """
    print(f"\n{'='*50}")
    print(f"Precomputing features for {split} split")
    print(f"{'='*50}\n")
    
    # Load vision encoder
    print(f"Loading vision encoder: {vision_model_name}")
    vision_encoder = CLIPVisionModel.from_pretrained(vision_model_name)
    vision_encoder = vision_encoder.to(device)
    vision_encoder.eval()
    
    image_processor = CLIPImageProcessor.from_pretrained(vision_model_name)
    
    # Create dataset (without tokenizer since we only need images)
    print(f"Loading dataset...")
    dataset = COCOCaptionDataset(
        split=split,
        image_processor=image_processor,
        tokenizer=None,  # We don't need text processing
        subset_size=subset_size,
        use_precomputed_features=False
    )
    
    print(f"Dataset size: {len(dataset)} samples")
    
    # Create dataloader
    def collate_fn(batch):
        """Simple collate for images only."""
        pixel_values = torch.stack([x['pixel_values'] for x in batch])
        return pixel_values
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    # Extract features
    print(f"Extracting features...")
    all_features = []
    
    with torch.no_grad():
        for batch_pixel_values in tqdm(dataloader):
            batch_pixel_values = batch_pixel_values.to(device)
            
            # Extract features
            outputs = vision_encoder(batch_pixel_values)
            features = outputs.last_hidden_state  # (batch, num_patches, hidden_dim)
            
            # Move to CPU and convert to numpy
            features = features.cpu().numpy()
            all_features.extend(features)
    
    # Convert to numpy array
    all_features = np.array(all_features)
    print(f"\nExtracted features shape: {all_features.shape}")
    print(f"Memory size: {all_features.nbytes / 1024**2:.2f} MB")
    
    # Save features
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / f"{split}_features.pkl"
    print(f"\nSaving features to {output_path}")
    
    with open(output_path, 'wb') as f:
        pickle.dump(all_features, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"Features saved successfully!")
    
    # Save metadata
    metadata = {
        'split': split,
        'num_samples': len(all_features),
        'feature_shape': all_features[0].shape,
        'vision_model': vision_model_name,
    }
    
    metadata_path = output_dir / f"{split}_metadata.pkl"
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Metadata saved to {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description="Precompute vision features")
    parser.add_argument(
        '--split',
        type=str,
        choices=['train', 'validation', 'both'],
        default='both',
        help='Dataset split to process'
    )
    parser.add_argument(
        '--vision_model',
        type=str,
        default='openai/clip-vit-base-patch32',
        help='Vision model to use'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./cache/features',
        help='Output directory for features'
    )
    parser.add_argument(
        '--train_subset_size',
        type=int,
        default=5000,
        help='Number of training samples to process'
    )
    parser.add_argument(
        '--val_subset_size',
        type=int,
        default=500,
        help='Number of validation samples to process'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for processing'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='mps',
        choices=['mps', 'cuda', 'cpu'],
        help='Device to use'
    )
    
    args = parser.parse_args()
    
    # Check device availability
    if args.device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        args.device = 'cpu'
    elif args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    
    # Process splits
    splits_to_process = []
    if args.split == 'both':
        splits_to_process = [
            ('train', args.train_subset_size),
            ('validation', args.val_subset_size)
        ]
    else:
        subset_size = args.train_subset_size if args.split == 'train' else args.val_subset_size
        splits_to_process = [(args.split, subset_size)]
    
    # Precompute features for each split
    for split, subset_size in splits_to_process:
        precompute_features(
            split=split,
            vision_model_name=args.vision_model,
            output_dir=args.output_dir,
            subset_size=subset_size,
            batch_size=args.batch_size,
            device=args.device
        )
    
    print("\n" + "="*50)
    print("All features precomputed successfully!")
    print("="*50)
    print("\nTo use precomputed features in training:")
    print("1. Set 'use_precomputed_features: true' in your config")
    print(f"2. Set 'features_cache_dir: \"{args.output_dir}\"' in your config")


if __name__ == "__main__":
    main()
