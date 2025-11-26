"""
Modality Gap Analysis

Analyzes the alignment between vision and language embeddings.
Computes statistics like mean, variance, L2 norms, and PCA overlap.
"""

import torch
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import yaml
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.multimodal_model import MultimodalLLM
from src.data.dataset import COCOCaptionDataset, collate_fn
from transformers import CLIPImageProcessor, AutoTokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def extract_embeddings(
    model: MultimodalLLM,
    dataloader: DataLoader,
    device: str,
    num_samples: int = 500
):
    """
    Extract vision and text embeddings for analysis.
    
    Returns:
        vision_embeds: (num_samples * num_patches, vision_dim)
        text_embeds: (num_samples * seq_len, language_dim)
    """
    model.eval()
    
    vision_embeds_list = []
    text_embeds_list = []
    projected_vision_list = []
    
    num_processed = 0
    
    print("Extracting embeddings...")
    for batch in tqdm(dataloader):
        if num_processed >= num_samples:
            break
        
        pixel_values = batch['pixel_values']
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)
        
        vision_features = batch['vision_features']
        if vision_features is not None:
            vision_features = vision_features.to(device)
        
        input_ids = batch['input_ids'].to(device)
        
        # Get vision embeddings
        if vision_features is None:
            vision_features = model.encode_images(pixel_values)
        
        # Project vision features
        projected_vision = model.connector(vision_features)
        
        # Get text embeddings
        text_embeds = model.language_model.get_input_embeddings()(input_ids)
        
        # Collect
        vision_embeds_list.append(vision_features.cpu())
        projected_vision_list.append(projected_vision.cpu())
        text_embeds_list.append(text_embeds.cpu())
        
        num_processed += pixel_values.shape[0] if pixel_values is not None else vision_features.shape[0]
    
    # Concatenate
    vision_embeds = torch.cat(vision_embeds_list, dim=0)
    projected_vision = torch.cat(projected_vision_list, dim=0)
    text_embeds = torch.cat(text_embeds_list, dim=0)
    
    # Flatten patch/sequence dimensions
    vision_embeds = vision_embeds.reshape(-1, vision_embeds.shape[-1])
    projected_vision = projected_vision.reshape(-1, projected_vision.shape[-1])
    text_embeds = text_embeds.reshape(-1, text_embeds.shape[-1])
    
    return vision_embeds, projected_vision, text_embeds


def compute_statistics(embeds: torch.Tensor, name: str):
    """Compute and print embedding statistics."""
    mean = embeds.mean(dim=0)
    std = embeds.std(dim=0)
    l2_norms = torch.norm(embeds, p=2, dim=1)
    
    print(f"\n{name} Statistics:")
    print(f"  Shape: {embeds.shape}")
    print(f"  Mean (avg across dims): {mean.mean().item():.4f}")
    print(f"  Std (avg across dims): {std.mean().item():.4f}")
    print(f"  L2 Norm (mean): {l2_norms.mean().item():.4f}")
    print(f"  L2 Norm (std): {l2_norms.std().item():.4f}")
    
    return {
        'mean': mean.numpy(),
        'std': std.numpy(),
        'l2_norms': l2_norms.numpy()
    }


def analyze_pca_overlap(
    vision_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    n_components: int = 50
):
    """
    Analyze PCA component overlap between modalities.
    """
    print(f"\nPerforming PCA analysis with {n_components} components...")
    
    # Sample for efficiency
    max_samples = 10000
    if vision_embeds.shape[0] > max_samples:
        indices = torch.randperm(vision_embeds.shape[0])[:max_samples]
        vision_embeds = vision_embeds[indices]
    if text_embeds.shape[0] > max_samples:
        indices = torch.randperm(text_embeds.shape[0])[:max_samples]
        text_embeds = text_embeds[indices]
    
    # Fit PCA
    pca_vision = PCA(n_components=n_components)
    pca_text = PCA(n_components=n_components)
    
    vision_pca = pca_vision.fit_transform(vision_embeds.numpy())
    text_pca = pca_text.fit_transform(text_embeds.numpy())
    
    # Compute cosine similarity between principal components
    vision_components = pca_vision.components_
    text_components = pca_text.components_
    
    # Normalize
    vision_components = vision_components / np.linalg.norm(vision_components, axis=1, keepdims=True)
    text_components = text_components / np.linalg.norm(text_components, axis=1, keepdims=True)
    
    # Compute similarity matrix
    similarity_matrix = np.abs(vision_components @ text_components.T)
    
    print(f"Max component overlap: {similarity_matrix.max():.4f}")
    print(f"Mean component overlap: {similarity_matrix.mean():.4f}")
    
    return {
        'vision_explained_variance': pca_vision.explained_variance_ratio_,
        'text_explained_variance': pca_text.explained_variance_ratio_,
        'similarity_matrix': similarity_matrix
    }


def plot_analysis(stats_dict: dict, pca_dict: dict, output_dir: Path):
    """Create visualization plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot 1: L2 norm distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (name, stats) in enumerate(stats_dict.items()):
        axes[idx].hist(stats['l2_norms'], bins=50, alpha=0.7, edgecolor='black')
        axes[idx].set_title(f'{name} L2 Norms')
        axes[idx].set_xlabel('L2 Norm')
        axes[idx].set_ylabel('Frequency')
        axes[idx].axvline(stats['l2_norms'].mean(), color='red', linestyle='--', label='Mean')
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'l2_norms.png', dpi=150)
    plt.close()
    
    # Plot 2: PCA explained variance
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(np.cumsum(pca_dict['vision_explained_variance']), label='Vision', marker='o')
    ax.plot(np.cumsum(pca_dict['text_explained_variance']), label='Text', marker='s')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Explained Variance')
    ax.set_title('PCA Explained Variance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'pca_explained_variance.png', dpi=150)
    plt.close()
    
    # Plot 3: Component similarity heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(
        pca_dict['similarity_matrix'][:20, :20],  # Show first 20 components
        cmap='viridis',
        ax=ax,
        cbar_kws={'label': 'Absolute Cosine Similarity'}
    )
    ax.set_xlabel('Text Principal Components')
    ax.set_ylabel('Vision Principal Components')
    ax.set_title('Cross-Modal Component Similarity')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'component_similarity.png', dpi=150)
    plt.close()
    
    print(f"\nPlots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Analyze modality gap")
    parser.add_argument('--config', type=str, required=True, help='Config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint')
    parser.add_argument('--num_samples', type=int, default=500, help='Number of samples')
    parser.add_argument('--output_dir', type=str, default='./analysis_results', help='Output directory')
    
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
    
    # Create dataset
    print("\nLoading dataset...")
    dataset = COCOCaptionDataset(
        split="validation",
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=config['max_length'],
        subset_size=args.num_samples,
        use_precomputed_features=config.get('use_precomputed_features', False),
        features_cache_dir=config.get('features_cache_dir')
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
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
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.connector.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # Extract embeddings
    vision_embeds, projected_vision, text_embeds = extract_embeddings(
        model, dataloader, device, num_samples=args.num_samples
    )
    
    # Compute statistics
    print("\n" + "="*60)
    print("MODALITY GAP ANALYSIS")
    print("="*60)
    
    stats_dict = {
        'Vision (Pre-Connector)': compute_statistics(vision_embeds, 'Vision (Pre-Connector)'),
        'Vision (Post-Connector)': compute_statistics(projected_vision, 'Vision (Post-Connector)'),
        'Text': compute_statistics(text_embeds, 'Text')
    }
    
    # PCA analysis
    pca_dict = analyze_pca_overlap(projected_vision, text_embeds, n_components=50)
    
    # Create plots
    plot_analysis(stats_dict, pca_dict, Path(args.output_dir))
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
