"""
LoRA/QLoRA training pilot for lightweight model adaptation.

This demonstrates feasibility of adapter-based fine-tuning on limited hardware.
"""

import torch
from torch.utils.data import DataLoader
import argparse
import yaml
from pathlib import Path
from tqdm import tqdm
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.multimodal_model import MultimodalLLM
from src.data.dataset import COCOCaptionDataset, create_dataloaders
from transformers import CLIPImageProcessor, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from torch.utils.tensorboard import SummaryWriter


class LoRATrainer:
    """
    Trainer for LoRA adaptation.
    """
    
    def __init__(
        self,
        model: MultimodalLLM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: str = "mps"
    ):
        self.base_model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Apply LoRA to language model
        print("\nApplying LoRA adapters to language model...")
        lora_config = LoraConfig(
            r=config.get('lora_r', 8),
            lora_alpha=config.get('lora_alpha', 16),
            target_modules=config.get('lora_target_modules', ["q_proj", "v_proj"]),
            lora_dropout=config.get('lora_dropout', 0.1),
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        # Apply LoRA
        self.model = get_peft_model(model.language_model, lora_config)
        self.model.print_trainable_parameters()
        
        # Move to device
        self.base_model.to(device)
        
        # Get trainable parameters (LoRA + connector)
        trainable_params = []
        trainable_params.extend(self.model.parameters())
        trainable_params.extend(self.base_model.connector.parameters())
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )
        
        # Scheduler
        total_steps = len(train_loader) * config['num_epochs'] // config['gradient_accumulation_steps']
        warmup_steps = int(total_steps * config.get('warmup_ratio', 0.1))
        
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config['learning_rate'],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps
        )
        
        # Logging
        self.writer = SummaryWriter(log_dir=config['log_dir'])
        self.global_step = 0
        self.current_epoch = 0
        
        Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.base_model.train()
        self.model.train()
        
        # Keep vision encoder in eval
        self.base_model.vision_encoder.eval()
        
        total_loss = 0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            pixel_values = batch['pixel_values'].to(self.device) if batch['pixel_values'] is not None else None
            vision_features = batch['vision_features'].to(self.device) if batch['vision_features'] is not None else None
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Get vision features
            if vision_features is None:
                vision_features = self.base_model.encode_images(pixel_values)
            
            # Project through connector
            projected_vision = self.base_model.connector(vision_features)
            
            # Get text embeddings
            text_embeds = self.model.get_input_embeddings()(input_ids)
            
            # Combine
            combined_embeds = torch.cat([projected_vision, text_embeds], dim=1)
            
            # Create attention mask
            vision_attention_mask = torch.ones(
                projected_vision.shape[0], projected_vision.shape[1],
                dtype=attention_mask.dtype,
                device=attention_mask.device
            )
            combined_attention_mask = torch.cat([vision_attention_mask, attention_mask], dim=1)
            
            # Prepare labels
            vision_labels = torch.full(
                (labels.shape[0], projected_vision.shape[1]),
                -100,
                dtype=labels.dtype,
                device=labels.device
            )
            combined_labels = torch.cat([vision_labels, labels], dim=1)
            
            # Forward
            outputs = self.model(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention_mask,
                labels=combined_labels,
                return_dict=True
            )
            
            loss = outputs.loss / self.config['gradient_accumulation_steps']
            loss.backward()
            
            # Update
            if (batch_idx + 1) % self.config['gradient_accumulation_steps'] == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.optimizer.param_groups[0]['params'],
                    self.config.get('max_grad_norm', 1.0)
                )
                
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                self.writer.add_scalar('train/loss', loss.item() * self.config['gradient_accumulation_steps'], self.global_step)
                self.writer.add_scalar('train/lr', self.scheduler.get_last_lr()[0], self.global_step)
            
            total_loss += loss.item() * self.config['gradient_accumulation_steps']
            num_batches += 1
            
            progress_bar.set_postfix({'loss': f"{loss.item() * self.config['gradient_accumulation_steps']:.4f}"})
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> float:
        """Validate."""
        self.base_model.eval()
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            pixel_values = batch['pixel_values'].to(self.device) if batch['pixel_values'] is not None else None
            vision_features = batch['vision_features'].to(self.device) if batch['vision_features'] is not None else None
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            if vision_features is None:
                vision_features = self.base_model.encode_images(pixel_values)
            
            projected_vision = self.base_model.connector(vision_features)
            text_embeds = self.model.get_input_embeddings()(input_ids)
            combined_embeds = torch.cat([projected_vision, text_embeds], dim=1)
            
            vision_attention_mask = torch.ones(
                projected_vision.shape[0], projected_vision.shape[1],
                dtype=attention_mask.dtype,
                device=attention_mask.device
            )
            combined_attention_mask = torch.cat([vision_attention_mask, attention_mask], dim=1)
            
            vision_labels = torch.full(
                (labels.shape[0], projected_vision.shape[1]),
                -100,
                dtype=labels.dtype,
                device=labels.device
            )
            combined_labels = torch.cat([vision_labels, labels], dim=1)
            
            outputs = self.model(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention_mask,
                labels=combined_labels,
                return_dict=True
            )
            
            total_loss += outputs.loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.writer.add_scalar('val/loss', avg_loss, self.global_step)
        
        return avg_loss
    
    def save_checkpoint(self):
        """Save LoRA adapters and connector."""
        checkpoint_dir = Path(self.config['checkpoint_dir'])
        
        # Save LoRA adapters
        self.model.save_pretrained(checkpoint_dir / 'lora_adapters')
        
        # Save connector
        torch.save({
            'connector_state_dict': self.base_model.connector.state_dict(),
            'epoch': self.current_epoch,
            'config': self.config
        }, checkpoint_dir / 'connector.pt')
        
        print(f"Saved checkpoint to {checkpoint_dir}")
    
    def train(self):
        """Main training loop."""
        print(f"\nStarting LoRA training for {self.config['num_epochs']} epochs")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config['num_epochs']):
            self.current_epoch = epoch
            
            train_loss = self.train_epoch()
            print(f"\nEpoch {epoch} - Train Loss: {train_loss:.4f}")
            
            val_loss = self.validate()
            print(f"Epoch {epoch} - Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint()
        
        self.writer.close()
        print("\nLoRA training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train with LoRA adapters")
    parser.add_argument('--config', type=str, default='config/lora_config.yaml', help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Device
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
        subset_size=config.get('train_subset_size', 1000),  # Smaller for pilot
        use_precomputed_features=config.get('use_precomputed_features', False),
        features_cache_dir=config.get('features_cache_dir')
    )
    
    val_dataset = COCOCaptionDataset(
        split="validation",
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=config['max_length'],
        subset_size=config.get('val_subset_size', 100),
        use_precomputed_features=config.get('use_precomputed_features', False),
        features_cache_dir=config.get('features_cache_dir')
    )
    
    train_loader, val_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        batch_size=config['batch_size'],
        num_workers=0
    )
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Initialize model
    print("\nInitializing model...")
    base_model = MultimodalLLM(
        vision_model_name=config['vision_model'],
        language_model_name=config['language_model'],
        connector_type='linear',  # Use linear for LoRA pilot
        freeze_vision=True,
        freeze_language=False  # Will be managed by LoRA
    )
    
    # Train
    trainer = LoRATrainer(
        model=base_model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    trainer.train()


if __name__ == "__main__":
    main()
