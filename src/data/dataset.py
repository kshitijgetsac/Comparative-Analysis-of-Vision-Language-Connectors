# Using reliable COCO loader with official COCO API  
from src.data.reliable_coco import ReliableCOCODataset as COCOCaptionDataset
from src.data.reliable_coco import collate_fn, create_dataloaders

__all__ = ['COCOCaptionDataset', 'collate_fn', 'create_dataloaders']
