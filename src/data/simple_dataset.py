"""
Simple COCO Dataset Loader - Fallback Implementation
Use this if the HuggingFace datasets library has issues.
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


class SimpleCOCODataset(Dataset):
    """
    Simple COCO dataset that downloads and uses annotations directly.
    """
    
    def __init__(
        self,
        split: str = "train",
        image_processor: Optional[CLIPImageProcessor] = None,
        tokenizer: Optional[AutoTokenizer] = None,
        max_length: int = 77,
        subset_size: Optional[int] = 5000,
        data_dir: str = "./data/coco",
        prompt_template: str = "A photo of",
    ):
        self.split = split
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Download and load annotations
        self.annotations = self._load_annotations(split)
        
        # Subset if needed
        if subset_size and subset_size < len(self.annotations):
            import random
            random.seed(42)
            self.annotations = random.sample(self.annotations, subset_size)
        
        print(f"✓ Loaded {len(self.annotations)} COCO {split} examples")
    
    def _load_annotations(self, split):
        """Load COCO annotations."""
        # Use Karpathy split
        anno_file = self.data_dir / f"coco_karpathy_{split}.json"
        
        if not anno_file.exists():
            print(f"Downloading COCO Karpathy {split} annotations...")
            url = f"https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets/coco_karpathy_{split}.json"
            
            try:
                response = requests.get(url, stream=True)
                response.raise_for_status()
                
                with open(anno_file, 'wb') as f:
                    for chunk in tqdm(response.iter_content(chunk_size=8192)):
                        f.write(chunk)
                print(f"✓ Downloaded to {anno_file}")
            except Exception as e:
                print(f"Failed to download annotations: {e}")
                print("\nAlternative: Manually download COCO annotations")
                print("1. Go to: https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets/dataset_coco.json")
                print(f"2. Save as: {anno_file}")
                raise
        
        with open(anno_file, 'r') as f:
            data = json.load(f)
        
        # Extract image-caption pairs
        annotations = []
        for item in data['images']:
            if item['split'] == split:
                # Get first caption
                caption = item['sentences'][0]['raw']
                annotations.append({
                    'image_url': item['filename'],
                    'caption': caption,
                    'image_id': item['imgid']
                })
        
        return annotations
    
    def _download_image(self, image_id, url):
        """Download an image if not already cached."""
        image_path = self.data_dir / "images" / f"{image_id}.jpg"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not image_path.exists():
            try:
                response = requests.get(url, stream=True, timeout=10)
                response.raise_for_status()
                with open(image_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            except Exception as e:
                print(f"Failed to download {url}: {e}")
                return None
        
        return image_path
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        """Get a single example."""
        anno = self.annotations[idx]
        
        # Try to load/download image
        image_path = self._download_image(anno['image_id'], anno['image_url'])
        
        if image_path is None or not image_path.exists():
            # Return a dummy example if image unavailable
            print(f"Warning: Could not load image {anno['image_id']}, using placeholder")
            image = Image.new('RGB', (224, 224), color='gray')
        else:
            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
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
        caption = anno['caption']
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


# Alias for compatibility
COCOCaptionDataset = SimpleCOCODataset
