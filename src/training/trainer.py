"""
Training script for multimodal LLM connector.

Supports:
- Gradient accumulation for memory efficiency
- Mixed precision training (when available)
- Checkpoint saving and resuming
- TensorBoard logging
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import yaml
from pathlib import Path
from tqdm import tqdm
import argparse
from typing import Dict, Any
import time

from src.models.multimodal_model import MultimodalLLM
from src.data.dataset import COCOCaptionDataset, create_dataloaders
from transformers import CLIPImageProcessor, AutoTokenizer


class Trainer:
    """
    Trainer class for multimodal connector.
    """
    
    def __init__(
        self,
        model: MultimodalLLM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: str = "mps"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Optimizer - only optimize connector parameters
        self.optimizer = torch.optim.AdamW(
            self.model.get_trainable_parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )
        
        # Learning rate scheduler
        total_steps = len(train_loader) * config['num_epochs'] // config['gradient_accumulation_steps']
        warmup_steps = int(total_steps * config.get('warmup_ratio', 0.1))
        
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config['learning_rate'],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos'
        )
        
        # Setup logging
        self.writer = SummaryWriter(log_dir=config['log_dir'])
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Create checkpoint directory
        Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        # Keep vision encoder and LLM in eval mode
        self.model.vision_encoder.eval()
        self.model.language_model.eval()
        
        total_loss = 0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            pixel_values = batch['pixel_values'].to(self.device) if batch['pixel_values'] is not None else None
            vision_features = batch['vision_features'].to(self.device) if batch['vision_features'] is not None else None
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                vision_features=vision_features,
                labels=labels
            )
            
            loss = outputs.loss / self.config['gradient_accumulation_steps']
            
            # Backward pass
            loss.backward()
            
            # Update weights every gradient_accumulation_steps
            if (batch_idx + 1) % self.config['gradient_accumulation_steps'] == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.get_trainable_parameters(),
                    self.config.get('max_grad_norm', 1.0)
                )
                
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                # Log metrics
                self.writer.add_scalar('train/loss', loss.item() * self.config['gradient_accumulation_steps'], self.global_step)
                self.writer.add_scalar('train/lr', self.scheduler.get_last_lr()[0], self.global_step)
            
            total_loss += loss.item() * self.config['gradient_accumulation_steps']
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item() * self.config['gradient_accumulation_steps']:.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> float:
        """
        Validate on validation set.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            # Move batch to device
            pixel_values = batch['pixel_values'].to(self.device) if batch['pixel_values'] is not None else None
            vision_features = batch['vision_features'].to(self.device) if batch['vision_features'] is not None else None
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                vision_features=vision_features,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.writer.add_scalar('val/loss', avg_loss, self.global_step)
        
        return avg_loss
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.connector.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = Path(self.config['checkpoint_dir']) / 'latest.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = Path(self.config['checkpoint_dir']) / 'best.pt'
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint with val_loss={self.best_val_loss:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.connector.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop."""
        print(f"\nStarting training for {self.config['num_epochs']} epochs")
        print(f"Device: {self.device}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Gradient accumulation steps: {self.config['gradient_accumulation_steps']}")
        print(f"Effective batch size: {self.config['batch_size'] * self.config['gradient_accumulation_steps']}")
        
        self.model.print_trainable_parameters()
        
        for epoch in range(self.current_epoch, self.config['num_epochs']):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            print(f"\nEpoch {epoch} - Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            print(f"Epoch {epoch} - Val Loss: {val_loss:.4f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            self.save_checkpoint(is_best=is_best)
        
        self.writer.close()
        print("\nTraining complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train multimodal connector")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seed
    torch.manual_seed(config.get('seed', 42))
    
    # Determine device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    
    # Initialize processors
    image_processor = CLIPImageProcessor.from_pretrained(config['vision_model'])
    tokenizer = AutoTokenizer.from_pretrained(config['language_model'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = COCOCaptionDataset(
        split="train",
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=config['max_length'],
        subset_size=config.get('train_subset_size'),
        use_precomputed_features=config.get('use_precomputed_features', False),
        features_cache_dir=config.get('features_cache_dir')
    )
    
    val_dataset = COCOCaptionDataset(
        split="validation",
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=config['max_length'],
        subset_size=config.get('val_subset_size'),
        use_precomputed_features=config.get('use_precomputed_features', False),
        features_cache_dir=config.get('features_cache_dir')
    )
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        batch_size=config['batch_size'],
        num_workers=0  # Keep 0 for MPS
    )
    
    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Val dataset: {len(val_dataset)} samples")
    
    # Initialize model
    print("\nInitializing model...")
    model = MultimodalLLM(
        vision_model_name=config['vision_model'],
        language_model_name=config['language_model'],
        connector_type=config['connector_type'],
        connector_kwargs=config.get('connector_kwargs', {}),
        freeze_vision=True,
        freeze_language=True
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
