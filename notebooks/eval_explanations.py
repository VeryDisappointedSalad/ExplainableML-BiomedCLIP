"""
Evaluation script for XAI methods.

Evaluates all 5 XAI methods using insertion/deletion metrics:
1. IntegratedGradients
2. CheferAttribution  
3. AttentionRollout
4. GradientRollout
5. FIxLIP

Metrics computed:
- Insertion AUC: Area under insertion curve (higher = better)
- Deletion AUC: Area under deletion curve (lower = better)  
- AID: Area between LIF and MIF curves (higher = better, more faithful)

Usage:
    cd biomedclip-xai
    conda run -n fixlip python notebooks/eval_explanations.py --num_samples 10 --n_steps 50

Results saved to: notebooks/Results/xai_evaluation_results.csv
"""

import argparse
import torch
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from typing import Dict, Any, Optional
import sys
import os
import warnings

warnings.filterwarnings('ignore')

# Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, "third_party/fixlip"))

# Results directory
results_dir = os.path.join(current_dir, "Results")
os.makedirs(results_dir, exist_ok=True)

# Imports
from biomed_src.dataset import load_brain_tumor_dataset, create_split
from biomed_src.model import BiomedCLIPClassifier
from biomed_src.train_utils import BrainTumorDataModule

# XAI methods
from biomed_src.xai.integrated_gradients import IntegratedGradients
from biomed_src.xai.chefer import CheferAttribution
from biomed_src.xai.fixlip_explainer import FIxLIPExplainer
from biomed_src.xai.attention_rollout import AttentionRollout
from biomed_src.xai.gradient_rollout import GradientRollout

# Evaluation metrics
from biomed_src.xai.eval import evaluate_explanation

from open_clip import create_model_from_pretrained, get_tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate XAI methods')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of samples to evaluate')
    parser.add_argument('--n_steps', type=int, default=50,
                        help='Number of steps for insertion/deletion curves')
    parser.add_argument('--fixlip_budget', type=int, default=2**15,
                        help='FIxLIP sampling budget (lower = faster)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV path (default: Results/xai_evaluation_results.csv)')
    parser.add_argument('--methods', type=str, nargs='+', 
                        default=['IG', 'Chefer', 'AttentionRollout', 'GradientRollout', 'FIxLIP'],
                        help='Methods to evaluate')
    return parser.parse_args()


def setup_models(project_root: str, device: torch.device, unique_labels: list):
    """Load base and fine-tuned models."""
    model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    checkpoint_path = os.path.join(project_root, "checkpoints", "shared_ckpt", "best.ckpt")
    
    print(f"Loading base BiomedCLIP model...")
    base_model, preprocess = create_model_from_pretrained(model_id)
    base_model = base_model.to(device).eval()
    tokenizer = get_tokenizer(model_id)
    
    # Load separate instance for fine-tuned model
    print(f"Loading fine-tuned classifier...")
    ft_clip_model, _ = create_model_from_pretrained(model_id)
    classifier = BiomedCLIPClassifier.load_from_checkpoint(
        checkpoint_path,
        clip_model=ft_clip_model,
        num_classes=len(unique_labels)
    ).to(device).eval()
    
    return base_model, classifier, preprocess, tokenizer


def get_text_query(label: str) -> str:
    """Convert label to text query."""
    if "normality" in label.lower():
        return "a photo of a normal brain"
    return f"a photo of a {label.lower()}"


def compute_attribution(
    method_name: str,
    image: Image.Image,
    label: str,
    target_idx: int,
    base_model: nn.Module,
    classifier: nn.Module,
    preprocess: Any,
    tokenizer: Any,
    device: torch.device,
    id2label: Dict[int, str],
    is_finetuned: bool = False,
    fixlip_budget: int = 2**15,
) -> np.ndarray:
    """
    Compute attribution map for a given method.
    
    Args:
        method_name: One of 'IG', 'Chefer', 'AttentionRollout', 'GradientRollout', 'FIxLIP'
        image: Input PIL image
        label: Class label string
        target_idx: Target class index
        base_model: Base CLIP model
        classifier: Fine-tuned classifier
        preprocess: Preprocessing function
        tokenizer: Text tokenizer
        device: Torch device
        id2label: Index to label mapping
        is_finetuned: Whether to use fine-tuned model
        fixlip_budget: Sampling budget for FIxLIP
        
    Returns:
        2D numpy array attribution map
    """
    text_query = get_text_query(label)
    
    # Select model (swap backbone if fine-tuned)
    if is_finetuned:
        original_visual = base_model.visual
        base_model.visual = classifier.visual
    
    try:
        if method_name == 'IG':
            for param in base_model.parameters():
                param.requires_grad = True
            explainer = IntegratedGradients(base_model, preprocess, device)
            attr = explainer.attribute(image, text_query=text_query, tokenizer=tokenizer)
            
        elif method_name == 'Chefer':
            for param in base_model.visual.parameters():
                param.requires_grad = True
            with torch.set_grad_enabled(True):
                explainer = CheferAttribution(base_model, preprocess, device)
                attr = explainer.attribute(image, text_query, tokenizer)
                
        elif method_name == 'AttentionRollout':
            explainer = AttentionRollout(base_model, preprocess, device, head_fusion="mean", discard_ratio=0.9)
            attr = explainer.attribute(image)
            
        elif method_name == 'GradientRollout':
            for param in base_model.visual.parameters():
                param.requires_grad = True
            explainer = GradientRollout(base_model, preprocess, device, discard_ratio=0.9)
            attr = explainer.attribute(image, text_query=text_query, tokenizer=tokenizer)
            
        elif method_name == 'FIxLIP':
            explainer = FIxLIPExplainer(
                model=base_model,
                preprocess=preprocess,
                device=device,
                tokenizer=tokenizer,
                id2label=id2label,
                budget=fixlip_budget,
                max_order=1,
                mode="banzhaf",
                batch_size=64,
                seed=42
            )
            # normalize=False to preserve sign information for proper evaluation
            # Positive values = increases similarity, Negative = decreases similarity
            attr = explainer.attribute(image, target_idx, normalize=False)
        else:
            raise ValueError(f"Unknown method: {method_name}")
            
    finally:
        # Restore original backbone
        if is_finetuned:
            base_model.visual = original_visual
    
    # Ensure attribution is 2D and properly shaped
    if attr.ndim == 1:
        grid_size = int(np.sqrt(len(attr)))
        attr = attr.reshape(grid_size, grid_size)
    
    return attr


def evaluate_single_sample(
    sample: Dict,
    base_model: nn.Module,
    classifier: nn.Module,
    preprocess: Any,
    tokenizer: Any,
    device: torch.device,
    label2id: Dict[str, int],
    id2label: Dict[int, str],
    methods: list,
    n_steps: int,
    fixlip_budget: int,
    sample_idx: int,
) -> list:
    """Evaluate all methods on a single sample."""
    image = sample['image']
    label = sample['labels']
    target_idx = label2id[label]
    
    results = []
    
    for method_name in methods:
        for model_type in ['Base', 'FineTuned']:
            is_finetuned = (model_type == 'FineTuned')
            
            try:
                # Compute attribution
                attr = compute_attribution(
                    method_name=method_name,
                    image=image,
                    label=label,
                    target_idx=target_idx,
                    base_model=base_model,
                    classifier=classifier,
                    preprocess=preprocess,
                    tokenizer=tokenizer,
                    device=device,
                    id2label=id2label,
                    is_finetuned=is_finetuned,
                    fixlip_budget=fixlip_budget,
                )
                
                # Evaluate using classifier for both (measures explanation quality for the task)
                # For FIxLIP, use absolute value sorting since both positive and negative
                # values can indicate importance (positive = increases similarity, negative = decreases)
                use_absolute = (method_name == 'FIxLIP')
                
                metrics = evaluate_explanation(
                    attribution_map=attr,
                    image=image,
                    model=base_model,
                    preprocess=preprocess,
                    device=device,
                    classifier=classifier,
                    target_class_idx=target_idx,
                    n_steps=n_steps,
                    use_absolute=use_absolute,
                )
                
                results.append({
                    'sample_idx': sample_idx,
                    'label': label,
                    'method': method_name,
                    'model_type': model_type,
                    'insertion_auc': metrics['insertion_auc'],
                    'deletion_auc': metrics['deletion_auc'],
                    'aid': metrics['aid'],
                })
                
            except Exception as e:
                print(f"    Error with {method_name}/{model_type}: {e}")
                results.append({
                    'sample_idx': sample_idx,
                    'label': label,
                    'method': method_name,
                    'model_type': model_type,
                    'insertion_auc': np.nan,
                    'deletion_auc': np.nan,
                    'aid': np.nan,
                })
    
    return results


def main():
    args = parse_args()
    
    # Set seeds
    pl.seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading dataset...")
    full_dataset = load_brain_tumor_dataset()
    splits = create_split(full_dataset, random_state=args.seed)
    val_dataset = splits['validation']
    
    unique_labels = sorted(list(set(full_dataset["labels"])))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Labels: {unique_labels}")
    
    # Load models
    print("\nLoading models...")
    base_model, classifier, preprocess, tokenizer = setup_models(
        project_root, device, unique_labels
    )
    
    # Select samples
    np.random.seed(args.seed)
    indices = np.random.choice(len(val_dataset), args.num_samples, replace=False)
    
    # Evaluate
    print(f"\nEvaluating {len(args.methods)} methods on {args.num_samples} samples...")
    print(f"Methods: {args.methods}")
    print(f"Steps per curve: {args.n_steps}")
    
    all_results = []
    
    for i, idx in enumerate(tqdm(indices, desc="Samples")):
        sample = val_dataset[int(idx)]
        print(f"\nSample {i+1}/{args.num_samples} (idx={idx}): {sample['labels']}")
        
        sample_results = evaluate_single_sample(
            sample=sample,
            base_model=base_model,
            classifier=classifier,
            preprocess=preprocess,
            tokenizer=tokenizer,
            device=device,
            label2id=label2id,
            id2label=id2label,
            methods=args.methods,
            n_steps=args.n_steps,
            fixlip_budget=args.fixlip_budget,
            sample_idx=int(idx),
        )
        all_results.extend(sample_results)
        
        # Print intermediate results
        df_temp = pd.DataFrame(sample_results)
        print(df_temp[['method', 'model_type', 'insertion_auc', 'deletion_auc', 'aid']].to_string(index=False))
    
    # Create results DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save results
    output_path = args.output or os.path.join(results_dir, 'xai_evaluation_results.csv')
    results_df.to_csv(output_path, index=False)
    print(f"\n✓ Results saved to: {output_path}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    summary = results_df.groupby(['method', 'model_type']).agg({
        'insertion_auc': ['mean', 'std'],
        'deletion_auc': ['mean', 'std'],
        'aid': ['mean', 'std'],
    }).round(4)
    
    print(summary)
    
    # Save summary
    summary_path = output_path.replace('.csv', '_summary.csv')
    summary.to_csv(summary_path)
    print(f"\n✓ Summary saved to: {summary_path}")
    
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)
    print("• Insertion AUC: Higher is better (important patches increase score faster)")
    print("• Deletion AUC: Lower is better (removing important patches decreases score faster)")
    print("• AID: Higher is better (larger gap between LIF and MIF = more faithful)")


if __name__ == "__main__":
    main()
