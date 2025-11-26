"""
Multimodal Model Architecture

Combines vision encoder (CLIP), connector, and language model (frozen).
"""

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, AutoModelForCausalLM, AutoTokenizer
from typing import Optional, Dict, Any
from .connectors import create_connector


class MultimodalLLM(nn.Module):
    """
    Multimodal LLM with frozen vision encoder and language model.
    Only the connector is trainable.
    """
    
    def __init__(
        self,
        vision_model_name: str = "openai/clip-vit-base-patch32",
        language_model_name: str = "facebook/opt-1.3b",
        connector_type: str = "linear",
        connector_kwargs: Optional[Dict[str, Any]] = None,
        freeze_vision: bool = True,
        freeze_language: bool = True,
    ):
        super().__init__()
        
        # Load vision encoder
        print(f"Loading vision model: {vision_model_name}")
        self.vision_encoder = CLIPVisionModel.from_pretrained(vision_model_name)
        vision_dim = self.vision_encoder.config.hidden_size
        
        if freeze_vision:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
            self.vision_encoder.eval()
            
        # Load language model
        print(f"Loading language model: {language_model_name}")
        self.language_model = AutoModelForCausalLM.from_pretrained(
            language_model_name,
            torch_dtype=torch.float32,  # Use float32 for MPS compatibility
            low_cpu_mem_usage=True
        )
        language_dim = self.language_model.config.hidden_size
        
        if freeze_language:
            for param in self.language_model.parameters():
                param.requires_grad = False
            self.language_model.eval()
            
        # Create connector
        print(f"Creating {connector_type} connector")
        connector_kwargs = connector_kwargs or {}
        self.connector = create_connector(
            connector_type=connector_type,
            vision_dim=vision_dim,
            language_dim=language_dim,
            **connector_kwargs
        )
        
        self.vision_dim = vision_dim
        self.language_dim = language_dim
        self.connector_type = connector_type
        
        # Special tokens
        self.image_token_id = None  # Will be set during training
        
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encode images using vision encoder.
        
        Args:
            pixel_values: (batch, channels, height, width)
        Returns:
            vision_features: (batch, num_patches, vision_dim)
        """
        with torch.no_grad() if not self.vision_encoder.training else torch.enable_grad():
            outputs = self.vision_encoder(pixel_values)
            # Use patch embeddings (excluding CLS token for some models)
            vision_features = outputs.last_hidden_state
        return vision_features
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        vision_features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass for multimodal model.
        
        Args:
            input_ids: (batch, seq_len) - tokenized text
            attention_mask: (batch, seq_len)
            pixel_values: (batch, 3, 224, 224) - images (optional if vision_features provided)
            vision_features: (batch, num_patches, vision_dim) - precomputed (optional)
            labels: (batch, seq_len) - for computing loss
            
        Returns:
            Dictionary with loss and logits
        """
        batch_size = input_ids.shape[0]
        
        # Get vision features (either compute or use precomputed)
        if vision_features is None:
            if pixel_values is None:
                raise ValueError("Either pixel_values or vision_features must be provided")
            vision_features = self.encode_images(pixel_values)
        
        # Project vision features through connector
        projected_vision = self.connector(vision_features)  # (batch, num_patches, language_dim)
        
        # Get text embeddings from language model
        text_embeds = self.language_model.get_input_embeddings()(input_ids)
        
        # Merge vision and text embeddings
        # Simple strategy: prepend vision tokens to text tokens
        combined_embeds = torch.cat([projected_vision, text_embeds], dim=1)
        
        # Create attention mask for combined sequence
        vision_attention_mask = torch.ones(
            batch_size, projected_vision.shape[1],
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        combined_attention_mask = torch.cat([vision_attention_mask, attention_mask], dim=1)
        
        # Forward through language model
        outputs = self.language_model(
            inputs_embeds=combined_embeds,
            attention_mask=combined_attention_mask,
            labels=self._prepare_labels(labels, projected_vision.shape[1]) if labels is not None else None,
            return_dict=True
        )
        
        return outputs
    
    def _prepare_labels(self, labels: torch.Tensor, num_vision_tokens: int) -> torch.Tensor:
        """
        Prepend -100 (ignore) labels for vision tokens.
        
        Args:
            labels: (batch, seq_len)
            num_vision_tokens: number of vision tokens to ignore
        Returns:
            combined_labels: (batch, num_vision_tokens + seq_len)
        """
        batch_size = labels.shape[0]
        vision_labels = torch.full(
            (batch_size, num_vision_tokens),
            -100,
            dtype=labels.dtype,
            device=labels.device
        )
        return torch.cat([vision_labels, labels], dim=1)
    
    def generate(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 50,
        **generation_kwargs
    ):
        """
        Generate captions for images.
        
        Args:
            pixel_values: (batch, 3, 224, 224)
            input_ids: (batch, prompt_len) - prompt tokens
            attention_mask: (batch, prompt_len)
            max_new_tokens: maximum tokens to generate
            **generation_kwargs: additional arguments for generation
            
        Returns:
            generated_ids: (batch, prompt_len + generated_len)
        """
        batch_size = pixel_values.shape[0]
        
        # Encode images
        vision_features = self.encode_images(pixel_values)
        projected_vision = self.connector(vision_features)
        
        # Get text embeddings
        text_embeds = self.language_model.get_input_embeddings()(input_ids)
        
        # Combine
        combined_embeds = torch.cat([projected_vision, text_embeds], dim=1)
        
        vision_attention_mask = torch.ones(
            batch_size, projected_vision.shape[1],
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        combined_attention_mask = torch.cat([vision_attention_mask, attention_mask], dim=1)
        
        # Generate
        outputs = self.language_model.generate(
            inputs_embeds=combined_embeds,
            attention_mask=combined_attention_mask,
            max_new_tokens=max_new_tokens,
            **generation_kwargs
        )
        
        return outputs
    
    def get_trainable_parameters(self):
        """Return only trainable parameters (connector)."""
        return [p for p in self.connector.parameters() if p.requires_grad]
    
    def print_trainable_parameters(self):
        """Print statistics about trainable parameters."""
        trainable_params = 0
        all_params = 0
        
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                print(f"Trainable: {name} - {param.numel():,} parameters")
        
        print(f"\nTotal parameters: {all_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Percentage trainable: {100 * trainable_params / all_params:.2f}%")


if __name__ == "__main__":
    # Test model initialization
    print("Testing MultimodalLLM initialization...\n")
    
    model = MultimodalLLM(
        vision_model_name="openai/clip-vit-base-patch32",
        language_model_name="facebook/opt-125m",  # Smaller for testing
        connector_type="linear",
        freeze_vision=True,
        freeze_language=True
    )
    
    print("\nTrainable parameters:")
    model.print_trainable_parameters()
    
    # Test forward pass
    batch_size = 2
    seq_len = 20
    
    pixel_values = torch.randn(batch_size, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    labels = input_ids.clone()
    
    print("\nTesting forward pass...")
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        labels=labels
    )
    
    print(f"Loss: {outputs.loss.item():.4f}")
    print(f"Logits shape: {outputs.logits.shape}")
