"""
Vision-Language Connector Modules

Implements three connector types:
1. Linear: Simple affine projection
2. MLP: Two-layer non-linear projection with GELU
3. Cross-Attention: Lightweight transformer block for vision-text alignment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LinearConnector(nn.Module):
    """Simple linear projection from vision to language space."""
    
    def __init__(self, vision_dim: int, language_dim: int, dropout: float = 0.1):
        super().__init__()
        self.projection = nn.Linear(vision_dim, language_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: (batch, num_patches, vision_dim)
        Returns:
            projected_features: (batch, num_patches, language_dim)
        """
        projected = self.projection(vision_features)
        return self.dropout(projected)


class MLPConnector(nn.Module):
    """Two-layer MLP projector with GELU activation."""
    
    def __init__(
        self, 
        vision_dim: int, 
        language_dim: int, 
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = (vision_dim + language_dim) // 2
            
        self.mlp = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, language_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: (batch, num_patches, vision_dim)
        Returns:
            projected_features: (batch, num_patches, language_dim)
        """
        return self.mlp(vision_features)


class CrossAttentionConnector(nn.Module):
    """
    Lightweight cross-attention connector where text queries attend to visual features.
    
    For efficiency, we use learnable query tokens instead of full text embeddings.
    """
    
    def __init__(
        self,
        vision_dim: int,
        language_dim: int,
        num_query_tokens: int = 32,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_query_tokens = num_query_tokens
        
        # Learnable query tokens that will attend to vision features
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, language_dim))
        
        # Project vision features to language dimension for cross-attention
        self.vision_proj = nn.Linear(vision_dim, language_dim)
        
        # Cross-attention layer
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=language_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward network for post-attention processing
        # Use 1.5x multiplier for balance between capacity and parameter count
        # This gives ~26M total params for the connector (reasonable for cross-attention)
        ffn_hidden_dim = int(language_dim * 1.5)
        self.ffn = nn.Sequential(
            nn.Linear(language_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, language_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(language_dim)
        self.norm2 = nn.LayerNorm(language_dim)
        
    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: (batch, num_patches, vision_dim)
        Returns:
            attended_features: (batch, num_query_tokens, language_dim)
        """
        batch_size = vision_features.shape[0]
        
        # Project vision features to language dimension
        vision_proj = self.vision_proj(vision_features)  # (B, num_patches, lang_dim)
        
        # Expand query tokens for batch
        queries = self.query_tokens.expand(batch_size, -1, -1)  # (B, num_query_tokens, lang_dim)
        
        # Cross-attention: queries attend to vision features
        attn_output, _ = self.cross_attention(
            query=queries,
            key=vision_proj,
            value=vision_proj
        )
        
        # Residual connection and normalization
        queries = self.norm1(queries + attn_output)
        
        # Feed-forward network with residual
        ffn_output = self.ffn(queries)
        output = self.norm2(queries + ffn_output)
        
        return output


def create_connector(
    connector_type: str,
    vision_dim: int,
    language_dim: int,
    **kwargs
) -> nn.Module:
    """
    Factory function to create connector modules.
    
    Args:
        connector_type: One of ['linear', 'mlp', 'cross_attention']
        vision_dim: Dimension of vision encoder output
        language_dim: Dimension of language model input
        **kwargs: Additional connector-specific arguments
        
    Returns:
        Connector module
    """
    connector_type = connector_type.lower()
    
    if connector_type == 'linear':
        return LinearConnector(vision_dim, language_dim, **kwargs)
    elif connector_type == 'mlp':
        return MLPConnector(vision_dim, language_dim, **kwargs)
    elif connector_type == 'cross_attention':
        return CrossAttentionConnector(vision_dim, language_dim, **kwargs)
    else:
        raise ValueError(f"Unknown connector type: {connector_type}")


if __name__ == "__main__":
    # Test connectors
    batch_size = 4
    num_patches = 196  # For 224x224 image with 16x16 patches
    vision_dim = 768   # CLIP ViT-B/32
    language_dim = 768 # Small LLM dimension
    
    vision_features = torch.randn(batch_size, num_patches, vision_dim)
    
    print("Testing Linear Connector...")
    linear_conn = LinearConnector(vision_dim, language_dim)
    linear_out = linear_conn(vision_features)
    print(f"Input shape: {vision_features.shape}")
    print(f"Output shape: {linear_out.shape}")
    print(f"Parameters: {sum(p.numel() for p in linear_conn.parameters()):,}\n")
    
    print("Testing MLP Connector...")
    mlp_conn = MLPConnector(vision_dim, language_dim)
    mlp_out = mlp_conn(vision_features)
    print(f"Output shape: {mlp_out.shape}")
    print(f"Parameters: {sum(p.numel() for p in mlp_conn.parameters()):,}\n")
    
    print("Testing Cross-Attention Connector...")
    cross_attn_conn = CrossAttentionConnector(vision_dim, language_dim, num_query_tokens=32)
    cross_attn_out = cross_attn_conn(vision_features)
    print(f"Output shape: {cross_attn_out.shape}")
    print(f"Parameters: {sum(p.numel() for p in cross_attn_conn.parameters()):,}")