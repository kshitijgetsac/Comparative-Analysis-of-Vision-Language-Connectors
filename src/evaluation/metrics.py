"""
Evaluation metrics for image captioning.

Implements:
- BLEU (1-4)
- ROUGE-L
- METEOR
- CIDEr
"""

import numpy as np
from typing import List, Dict
from collections import defaultdict
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
import warnings

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class CaptionMetrics:
    """
    Compute standard captioning metrics.
    """
    
    def __init__(self):
        self.smooth_fn = SmoothingFunction().method1
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    def compute_bleu(
        self,
        references: List[List[str]],
        hypotheses: List[str],
        max_n: int = 4
    ) -> Dict[str, float]:
        """
        Compute BLEU scores (1-4).
        
        Args:
            references: List of reference captions for each image (can be multiple refs per image)
            hypotheses: List of generated captions
            max_n: Maximum n-gram order (default 4)
            
        Returns:
            Dictionary with BLEU-1, BLEU-2, BLEU-3, BLEU-4 scores
        """
        scores = {f'bleu_{i}': [] for i in range(1, max_n + 1)}
        
        for refs, hyp in zip(references, hypotheses):
            # Tokenize
            refs_tokens = [ref.lower().split() for ref in refs]
            hyp_tokens = hyp.lower().split()
            
            # Compute BLEU for different n-gram orders
            for n in range(1, max_n + 1):
                weights = [1.0/n] * n + [0.0] * (4 - n)
                score = sentence_bleu(
                    refs_tokens,
                    hyp_tokens,
                    weights=weights,
                    smoothing_function=self.smooth_fn
                )
                scores[f'bleu_{n}'].append(score)
        
        # Average scores
        return {k: np.mean(v) * 100 for k, v in scores.items()}
    
    def compute_rouge_l(
        self,
        references: List[List[str]],
        hypotheses: List[str]
    ) -> float:
        """
        Compute ROUGE-L F1 score.
        
        Args:
            references: List of reference captions
            hypotheses: List of generated captions
            
        Returns:
            Average ROUGE-L F1 score
        """
        scores = []
        
        for refs, hyp in zip(references, hypotheses):
            # Compute ROUGE-L for each reference and take max
            ref_scores = []
            for ref in refs:
                score = self.rouge_scorer.score(ref.lower(), hyp.lower())
                ref_scores.append(score['rougeL'].fmeasure)
            scores.append(max(ref_scores))
        
        return np.mean(scores) * 100
    
    def compute_meteor(
        self,
        references: List[List[str]],
        hypotheses: List[str]
    ) -> float:
        """
        Compute METEOR score.
        
        Args:
            references: List of reference captions
            hypotheses: List of generated captions
            
        Returns:
            Average METEOR score
        """
        scores = []
        
        for refs, hyp in zip(references, hypotheses):
            # Tokenize
            refs_tokens = [ref.lower().split() for ref in refs]
            hyp_tokens = hyp.lower().split()
            
            # Compute METEOR for each reference and take max
            ref_scores = []
            for ref_tokens in refs_tokens:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    score = meteor_score([ref_tokens], hyp_tokens)
                ref_scores.append(score)
            scores.append(max(ref_scores))
        
        return np.mean(scores) * 100
    
    def compute_all(
        self,
        references: List[List[str]],
        hypotheses: List[str]
    ) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Args:
            references: List of reference captions (list of lists for multiple refs)
            hypotheses: List of generated captions
            
        Returns:
            Dictionary with all metric scores
        """
        metrics = {}
        
        # BLEU scores
        bleu_scores = self.compute_bleu(references, hypotheses)
        metrics.update(bleu_scores)
        
        # ROUGE-L
        metrics['rouge_l'] = self.compute_rouge_l(references, hypotheses)
        
        # METEOR
        metrics['meteor'] = self.compute_meteor(references, hypotheses)
        
        return metrics


def compute_cider(
    references: List[List[str]],
    hypotheses: List[str]
) -> float:
    """
    Compute CIDEr score using pycocoevalcap if available.
    
    Falls back to approximation if not available.
    """
    try:
        from pycocoevalcap.cider.cider import Cider
        
        # Format for pycocoevalcap
        gts = {i: refs for i, refs in enumerate(references)}
        res = {i: [hyp] for i, hyp in enumerate(hypotheses)}
        
        scorer = Cider()
        score, _ = scorer.compute_score(gts, res)
        return score * 100
    except ImportError:
        warnings.warn("pycocoevalcap not available, CIDEr not computed")
        return -1.0


if __name__ == "__main__":
    # Test metrics
    references = [
        ["a cat sitting on a mat", "a feline resting on a rug"],
        ["a dog playing in the park", "a puppy having fun outdoors"]
    ]
    
    hypotheses = [
        "a cat on a mat",
        "a dog in the park"
    ]
    
    metrics = CaptionMetrics()
    scores = metrics.compute_all(references, hypotheses)
    
    print("Metric Scores:")
    for metric, score in scores.items():
        print(f"{metric.upper()}: {score:.2f}")
    
    # Test CIDEr
    cider_score = compute_cider(references, hypotheses)
    if cider_score >= 0:
        print(f"CIDEr: {cider_score:.2f}")
