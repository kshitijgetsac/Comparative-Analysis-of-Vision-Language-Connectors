"""
Simple image-caption dataset loader - No HuggingFace dataset library needed!
Downloads and uses Flickr8k (smaller, faster) or creates dummy data for testing.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os
from pathlib import Path
from typing import Optional, Dict, Any
from transformers import CLIPImageProcessor, AutoTokenizer
import requests
from tqdm import tqdm
import zipfile
import random


class SimpleImageCaptionDataset(Dataset):
    """
    Simple image-caption dataset that works without HuggingFace datasets library.
    Options:
    1. Download Flickr8k (small, 8k images)
    2. Use dummy data for quick testing
    """
    
    def __init__(
        self,
        split: str = "train",
        image_processor: Optional[CLIPImageProcessor] = None,
        tokenizer: Optional[AutoTokenizer] = None,
        max_length: int = 77,
        subset_size: Optional[int] = None,
        data_dir: str = "./data",
        prompt_template: str = "A photo of",
        use_dummy: bool = False,  # Set True for instant testing
    ):
        self.split = split
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        if use_dummy:
            print("Creating dummy dataset for testing...")
            self.data = self._create_dummy_data()
        else:
            print(f"Loading {split} dataset...")
            self.data = self._load_or_download_dataset()
        
        # Subset if needed
        if subset_size and subset_size < len(self.data):
            random.seed(42)
            self.data = random.sample(self.data, subset_size)
        
        print(f"✓ Dataset ready with {len(self.data)} examples")
    
    def _create_dummy_data(self):
        """Create dummy data for instant testing."""
        dummy_dir = self.data_dir / "dummy"
        dummy_dir.mkdir(exist_ok=True)
        
        num_train = 1000 if self.split == "train" else 100
        
        data = []
        for i in range(num_train):
            img_path = dummy_dir / f"img_{i:04d}.jpg"
            
            # Create dummy image if doesn't exist
            if not img_path.exists():
                img = Image.new('RGB', (224, 224), 
                               color=(i % 255, (i*2) % 255, (i*3) % 255))
                img.save(img_path)
            
            data.append({
                'image_path': str(img_path),
                'caption': f"A colorful image with pattern number {i}"
            })
        
        return data
    
    def _load_or_download_dataset(self):
        """Load pre-downloaded data or use dummy."""
        # Check if we have any data already
        flickr_dir = self.data_dir / "flickr8k"
        
        if flickr_dir.exists():
            return self._load_flickr8k()
        else:
            print("No dataset found. Options:")
            print("1. Run with use_dummy=True for testing")
            print("2. Manually download Flickr8k to", flickr_dir)
            print("\nUsing dummy data for now...")
            return self._create_dummy_data()
    
    def _load_flickr8k(self):
        """Load Flickr8k if available."""
        flickr_dir = self.data_dir / "flickr8k"
        caption_file = flickr_dir / "captions.txt"
        
        if not caption_file.exists():
            print(f"Captions file not found: {caption_file}")
            return self._create_dummy_data()
        
        # Load captions
        image_captions = {}
        with open(caption_file, 'r') as f:
            next(f)  # Skip header
            for line in f:
                parts = line.strip().split(',', 1)
                if len(parts) == 2:
                    img_name, caption = parts
                    if img_name not in image_captions:
                        image_captions[img_name] = []
                    image_captions[img_name].append(caption)
        
        # Create data list
        data = []
        images_dir = flickr_dir / "Images"
        for img_name, captions in image_captions.items():
            img_path = images_dir / img_name
            if img_path.exists():
                data.append({
                    'image_path': str(img_path),
                    'caption': captions[0]  # Use first caption
                })
        
        # Split train/val (80/20)
        random.seed(42)
        random.shuffle(data)
        split_idx = int(len(data) * 0.8)
        
        if self.split == "train":
            return data[:split_idx]
        else:
            return data[split_idx:]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """Get a single example."""
        item = self.data[idx]
        
        # Load image
        try:
            image = Image.open(item['image_path']).convert('RGB')
        except Exception as e:
            print(f"Error loading {item['image_path']}: {e}")
            # Create dummy image on error
            image = Image.new('RGB', (224, 224), color='gray')
        
        # Process image
        if self.image_processor:
            pixel_values = self.image_processor(
                images=image,
                return_tensors="pt"
            )['pixel_values'].squeeze(0)
        else:
            pixel_values = None
        
        # Process text
        caption = item['caption']
        if self.tokenizer:
            text = f"{self.prompt_template} {caption}"
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            input_ids = encoding['input_ids'].squeeze(0)
            attention_mask = encoding['attention_mask'].squeeze(0)
            
            # Create labels (same as input_ids but with padding masked)
            labels = input_ids.clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
        else:
            input_ids = None
            attention_mask = None
            labels = None
        
        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'caption': caption
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        'pixel_values': torch.stack([x['pixel_values'] for x in batch]) if batch[0]['pixel_values'] is not None else None,
        'input_ids': torch.stack([x['input_ids'] for x in batch]) if batch[0]['input_ids'] is not None else None,
        'attention_mask': torch.stack([x['attention_mask'] for x in batch]) if batch[0]['attention_mask'] is not None else None,
        'labels': torch.stack([x['labels'] for x in batch]) if batch[0]['labels'] is not None else None,
    }


# Alias for compatibility
COCOCaptionDataset = SimpleImageCaptionDataset
