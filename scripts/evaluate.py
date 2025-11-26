"""
Evaluation script for multimodal model.

Generates captions and computes metrics on validation set.
"""

import torch
from torch.utils.data import DataLoader
import argparse
import yaml
from pathlib import Path
from tqdm import tqdm
import json
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.multimodal_model import MultimodalLLM
from src.data.dataset import COCOCaptionDataset, collate_fn
from src.evaluation.metrics import CaptionMetrics, compute_cider
from transformers import CLIPImageProcessor, AutoTokenizer


@torch.no_grad()
def evaluate_model(
    model: MultimodalLLM,
    dataloader: DataLoader,
    tokenizer: AutoTokenizer,
    device: str,
    max_new_tokens: int = 50,
    num_samples: int = None
):
    """
    Generate captions and compute metrics.
    
    Args:
        model: Multimodal model
        dataloader: Validation dataloader
        tokenizer: Tokenizer for decoding
        device: Device to use
        max_new_tokens: Max tokens to generate
        num_samples: Number of samples to evaluate (None for all)
        
    Returns:
        Dictionary with metrics and generated captions
    """
    model.eval()
    
    all_references = []
    all_hypotheses = []
    all_ground_truth = []
    
    num_processed = 0
    
    print("\nGenerating captions...")
    for batch in tqdm(dataloader):
        if num_samples and num_processed >= num_samples:
            break
        
        # Move to device
        pixel_values = batch['pixel_values']
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)
        
        vision_features = batch['vision_features']
        if vision_features is not None:
            vision_features = vision_features.to(device)
        
        # Create prompt
        prompt = "A photo of"
        prompt_ids = tokenizer.encode(prompt, return_tensors="pt")
        prompt_ids = prompt_ids.repeat(pixel_values.shape[0] if pixel_values is not None else vision_features.shape[0], 1).to(device)
        attention_mask = torch.ones_like(prompt_ids)
        
        # Generate
        if pixel_values is not None:
            generated_ids = model.generate(
                pixel_values=pixel_values,
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=3,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        else:
            # Use precomputed features
            projected_vision = model.connector(vision_features)
            text_embeds = model.language_model.get_input_embeddings()(prompt_ids)
            combined_embeds = torch.cat([projected_vision, text_embeds], dim=1)
            
            vision_attention_mask = torch.ones(
                vision_features.shape[0], projected_vision.shape[1],
                dtype=attention_mask.dtype,
                device=attention_mask.device
            )
            combined_attention_mask = torch.cat([vision_attention_mask, attention_mask], dim=1)
            
            generated_ids = model.language_model.generate(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=3,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode generated captions
        # Skip only the prompt tokens (vision tokens are already processed internally)
        prompt_len = prompt_ids.shape[1]
        start_idx = prompt_len
        
        for i, gen_ids in enumerate(generated_ids):
            generated_caption = tokenizer.decode(gen_ids[start_idx:], skip_special_tokens=True).strip()
            ground_truth_caption = batch['captions'][i]
            
            all_hypotheses.append(generated_caption)
            all_references.append([ground_truth_caption])  # Single reference
            all_ground_truth.append(ground_truth_caption)
        
        num_processed += len(batch['captions'])
    
    # Compute metrics
    print("\nComputing metrics...")
    metrics_calculator = CaptionMetrics()
    metrics = metrics_calculator.compute_all(all_references, all_hypotheses)
    
    # Add CIDEr if available
    cider_score = compute_cider(all_references, all_hypotheses)
    if cider_score >= 0:
        metrics['cider'] = cider_score
    
    return {
        'metrics': metrics,
        'references': all_ground_truth,
        'hypotheses': all_hypotheses
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate multimodal model")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--num_samples', type=int, default=None, help='Number of samples to evaluate')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results', help='Output directory')
    parser.add_argument('--max_new_tokens', type=int, default=50, help='Max tokens to generate')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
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
    
    # Create dataset
    print("\nLoading validation dataset...")
    val_dataset = COCOCaptionDataset(
        split="validation",
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=config['max_length'],
        subset_size=args.num_samples or config.get('val_subset_size'),
        use_precomputed_features=config.get('use_precomputed_features', False),
        features_cache_dir=config.get('features_cache_dir')
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    print(f"Validation dataset: {len(val_dataset)} samples")
    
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
    
    # Evaluate
    results = evaluate_model(
        model=model,
        dataloader=val_loader,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=args.max_new_tokens,
        num_samples=args.num_samples
    )
    
    # Print metrics
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for metric, score in results['metrics'].items():
        print(f"{metric.upper():15s}: {score:6.2f}")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(results['metrics'], f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    
    # Save sample generations
    samples_path = output_dir / 'sample_generations.json'
    sample_results = []
    for i in range(min(50, len(results['hypotheses']))):
        sample_results.append({
            'reference': results['references'][i],
            'generated': results['hypotheses'][i]
        })
    
    with open(samples_path, 'w') as f:
        json.dump(sample_results, f, indent=2)
    print(f"Sample generations saved to {samples_path}")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()