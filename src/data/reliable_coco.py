"""
Reliable COCO dataset loader using torchvision.datasets (no HuggingFace issues!)
This uses the official COCO API which is much more stable.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from transformers import CLIPImageProcessor, AutoTokenizer
import json
from pycocotools.coco import COCO
import requests
from tqdm import tqdm
import zipfile


class ReliableCOCODataset(Dataset):
    """
    COCO dataset using torchvision and official COCO API.
    Downloads data automatically on first run.
    """
    
    def __init__(
        self,
        split: str = "train",
        image_processor: Optional[CLIPImageProcessor] = None,
        tokenizer: Optional[AutoTokenizer] = None,
        max_length: int = 77,
        subset_size: Optional[int] = None,
        data_dir: str = "./data/coco",
        prompt_template: str = "A photo of",
        download: bool = True,
        use_precomputed_features: bool = False,  # Added for compatibility
        features_cache_dir: Optional[str] = None,  # Added for compatibility
    ):
        self.split = split
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.use_precomputed_features = use_precomputed_features
        self.features_cache_dir = features_cache_dir
        
        # Note: Precomputed features not supported in this version
        # Always processes images on-the-fly
        if use_precomputed_features:
            print("⚠️  Warning: use_precomputed_features=True not supported in ReliableCOCODataset")
            print("   Processing images on-the-fly instead.")
            self.use_precomputed_features = False
        
        # Download if needed
        if download:
            self._download_coco()
        
        # Load COCO annotations
        self.coco = self._load_coco_annotations()
        
        # Get image IDs
        self.img_ids = list(self.coco.imgs.keys())
        
        # Subset if requested
        if subset_size and subset_size < len(self.img_ids):
            import random
            random.seed(42)
            self.img_ids = random.sample(self.img_ids, subset_size)
        
        print(f"✓ Loaded {len(self.img_ids)} {split} images from COCO")
    
    def _download_coco(self):
        """Download COCO dataset files."""
        year = "2017"
        split_name = "train2017" if self.split == "train" else "val2017"
        
        # URLs
        images_url = f"http://images.cocodataset.org/zips/{split_name}.zip"
        annotations_url = f"http://images.cocodataset.org/annotations/annotations_trainval{year}.zip"
        
        images_dir = self.data_dir / split_name
        annotations_dir = self.data_dir / "annotations"
        
        # Download images if needed
        if not images_dir.exists():
            print(f"Downloading COCO {split_name} images (this takes 10-20 min)...")
            self._download_and_extract(images_url, self.data_dir)
        else:
            print(f"✓ Images already downloaded at {images_dir}")
        
        # Download annotations if needed
        annotation_file = annotations_dir / f"captions_{split_name}.json"
        if not annotation_file.exists():
            print(f"Downloading COCO annotations...")
            self._download_and_extract(annotations_url, self.data_dir)
        else:
            print(f"✓ Annotations already downloaded")
    
    def _download_and_extract(self, url: str, extract_to: Path):
        """Download and extract a zip file."""
        zip_path = extract_to / "temp.zip"
        
        # Download
        print(f"Downloading from {url}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        with open(zip_path, 'wb') as f, tqdm(
            total=total_size, unit='iB', unit_scale=True, desc="Downloading"
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        
        # Extract
        print(f"Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        
        # Cleanup
        zip_path.unlink()
        print(f"✓ Downloaded and extracted")
    
    def _load_coco_annotations(self):
        """Load COCO annotations using official API."""
        year = "2017"
        split_name = "train2017" if self.split == "train" else "val2017"
        annotation_file = self.data_dir / "annotations" / f"captions_{split_name}.json"
        
        if not annotation_file.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {annotation_file}\n"
                f"Please run with download=True to download COCO dataset."
            )
        
        print(f"Loading COCO annotations from {annotation_file}...")
        coco = COCO(str(annotation_file))
        return coco
    
    def __len__(self):
        return len(self.img_ids)
    
    def __getitem__(self, idx):
        """Get a single example."""
        img_id = self.img_ids[idx]
        
        # Get image info
        img_info = self.coco.imgs[img_id]
        img_filename = img_info['file_name']
        
        # Load image
        split_name = "train2017" if self.split == "train" else "val2017"
        img_path = self.data_dir / split_name / img_filename
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return dummy on error
            image = Image.new('RGB', (224, 224), color='gray')
        
        # Get captions
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        # Use first caption
        caption = anns[0]['caption'] if anns else "An image"
        
        # Process image
        if self.image_processor:
            pixel_values = self.image_processor(
                images=image,
                return_tensors="pt"
            )['pixel_values'].squeeze(0)
        else:
            pixel_values = None
        
        # Process text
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
            
            # Create labels
            labels = input_ids.clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
        else:
            input_ids = None
            attention_mask = None
            labels = None
        
        return {
            'pixel_values': pixel_values,
            'vision_features': None,  # Added for compatibility
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'caption': caption
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    pixel_values = None
    vision_features = None
    
    if batch[0]['pixel_values'] is not None:
        pixel_values = torch.stack([x['pixel_values'] for x in batch])
    
    if batch[0].get('vision_features') is not None:
        vision_features = torch.stack([torch.tensor(x['vision_features']) for x in batch])
    
    input_ids = torch.stack([x['input_ids'] for x in batch]) if batch[0]['input_ids'] is not None else None
    attention_mask = torch.stack([x['attention_mask'] for x in batch]) if batch[0]['attention_mask'] is not None else None
    labels = torch.stack([x['labels'] for x in batch]) if batch[0]['labels'] is not None else None
    
    captions = [x['caption'] for x in batch]
    
    return {
        'pixel_values': pixel_values,
        'vision_features': vision_features,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'captions': captions
    }


# Alias for compatibility
COCOCaptionDataset = ReliableCOCODataset


def create_dataloaders(
    train_dataset,
    val_dataset,
    batch_size: int = 8,
    num_workers: int = 0,
):
    """
    Create train and validation dataloaders.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset  
        batch_size: Batch size
        num_workers: Number of worker processes (keep 0 for MPS)
        
    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=False  # MPS doesn't support pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=False
    )
    
    return train_loader, val_loader