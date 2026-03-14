"""
Insertion/Deletion evaluation metrics for XAI methods.

Based on the FIxLIP evaluation framework:
- Insertion: Start with empty/masked image, progressively add patches by importance
- Deletion: Start with full image, progressively remove patches by importance
- AID (Area between curves): Measures faithfulness as difference between LIF and MIF curves

For a faithful explanation:
- MIF (Most Important First) deletion should cause rapid drop in score
- LIF (Least Important First) deletion should keep score high longer
- Higher AID = more faithful explanation
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, Callable, Any
from PIL import Image


def _create_patch_mask(
    coalition: np.ndarray,
    grid_size: int,
    image_size: int,
    n_channels: int = 3
) -> torch.Tensor:
    """
    Create a binary image mask from a coalition vector.
    
    Args:
        coalition: Boolean array of shape (n_patches,) indicating which patches are included
        grid_size: Number of patches per side (e.g., 14 for 14x14 grid)
        image_size: Full image size in pixels (e.g., 224)
        n_channels: Number of image channels (default 3 for RGB)
        
    Returns:
        Tensor of shape (1, n_channels, image_size, image_size)
    """
    patch_size = image_size // grid_size
    mask = np.zeros((image_size, image_size), dtype=np.float32)
    
    for i, included in enumerate(coalition):
        if included:
            row = i // grid_size
            col = i % grid_size
            y_start = row * patch_size
            y_end = y_start + patch_size
            x_start = col * patch_size
            x_end = x_start + patch_size
            mask[y_start:y_end, x_start:x_end] = 1.0
    
    # Expand to (1, C, H, W)
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
    mask_tensor = mask_tensor.expand(1, n_channels, image_size, image_size)
    return mask_tensor


def compute_insertion_deletion_curves(
    attribution_map: np.ndarray,
    image: Image.Image,
    model: nn.Module,
    preprocess: Callable,
    device: torch.device,
    classifier: Optional[nn.Module] = None,
    target_class_idx: int = 0,
    n_steps: Optional[int] = None,
    baseline_value: float = 0.0,
    use_absolute: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compute insertion and deletion curves for an attribution map.
    
    The attribution map is flattened and sorted. Patches are then inserted/deleted
    in order of importance (MIF = Most Important First, LIF = Least Important First).
    
    Args:
        attribution_map: 2D numpy array (grid_size x grid_size) of attribution values
        image: Original PIL image
        model: CLIP model (for encoding) or classifier
        preprocess: Image preprocessing function
        device: Torch device
        classifier: Optional classifier model (if None, uses CLIP similarity)
        target_class_idx: Target class index for classification score
        n_steps: Number of steps in the curve (default = number of patches)
        baseline_value: Value for masked pixels (default 0.0 = black)
        use_absolute: If True, sort by absolute value (for methods like FIxLIP where
                      both positive and negative values indicate importance).
                      If False (default), sort by raw value (highest = most important).
        
    Returns:
        Dictionary with:
            - 'deletion_mif': Predictions when deleting MIF (n_steps+1,)
            - 'deletion_lif': Predictions when deleting LIF (n_steps+1,)
            - 'insertion_mif': Predictions when inserting MIF (n_steps+1,)
            - 'insertion_lif': Predictions when inserting LIF (n_steps+1,)
    """
    grid_size = attribution_map.shape[0]
    n_patches = grid_size * grid_size
    
    if n_steps is None:
        n_steps = n_patches
    
    # Flatten and get sorted indices
    flat_attr = attribution_map.flatten()
    
    if use_absolute:
        # Sort by absolute value: highest |value| = most important
        # This is useful for FIxLIP where negative values also indicate importance
        sorted_indices = np.argsort(np.abs(flat_attr))  # ascending by |value|
    else:
        # Sort by raw value: highest value = most important
        sorted_indices = np.argsort(flat_attr)  # ascending order
    
    # Preprocess image
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    _, n_channels, image_size, _ = img_tensor.shape
    
    # Create baseline image (masked)
    baseline_img = torch.full_like(img_tensor, baseline_value)
    
    # Determine which model to use for scoring
    use_classifier = classifier is not None
    
    def get_score(masked_img: torch.Tensor) -> float:
        """Get model prediction score for masked image."""
        with torch.no_grad():
            if use_classifier:
                logits = classifier(masked_img)
                probs = torch.softmax(logits, dim=-1)
                return probs[0, target_class_idx].item()
            else:
                # Use visual encoder features (norm of output)
                if hasattr(model, 'encode_image'):
                    features = model.encode_image(masked_img)
                else:
                    features = model.visual(masked_img)
                return features.norm(dim=-1).mean().item()
    
    # Initialize arrays
    step_indices = np.linspace(0, n_patches, n_steps + 1, dtype=int)
    
    deletion_mif = np.zeros(n_steps + 1)
    deletion_lif = np.zeros(n_steps + 1)
    insertion_mif = np.zeros(n_steps + 1)
    insertion_lif = np.zeros(n_steps + 1)
    
    # Compute curves
    for step_idx, n_removed in enumerate(step_indices):
        # DELETION: Start with full image, remove patches
        # MIF: Remove most important first (from end of sorted)
        coalition_del_mif = np.ones(n_patches, dtype=bool)
        if n_removed > 0:
            coalition_del_mif[sorted_indices[-n_removed:]] = False
        
        # LIF: Remove least important first (from start of sorted)
        coalition_del_lif = np.ones(n_patches, dtype=bool)
        if n_removed > 0:
            coalition_del_lif[sorted_indices[:n_removed]] = False
        
        # INSERTION: Start with baseline, add patches
        n_added = n_patches - n_removed
        
        # MIF: Add most important first
        coalition_ins_mif = np.zeros(n_patches, dtype=bool)
        if n_added > 0:
            coalition_ins_mif[sorted_indices[-n_added:]] = True
        
        # LIF: Add least important first
        coalition_ins_lif = np.zeros(n_patches, dtype=bool)
        if n_added > 0:
            coalition_ins_lif[sorted_indices[:n_added]] = True
        
        # Create masked images
        mask_del_mif = _create_patch_mask(coalition_del_mif, grid_size, image_size, n_channels).to(device)
        mask_del_lif = _create_patch_mask(coalition_del_lif, grid_size, image_size, n_channels).to(device)
        mask_ins_mif = _create_patch_mask(coalition_ins_mif, grid_size, image_size, n_channels).to(device)
        mask_ins_lif = _create_patch_mask(coalition_ins_lif, grid_size, image_size, n_channels).to(device)
        
        # Apply masks
        img_del_mif = img_tensor * mask_del_mif + baseline_img * (1 - mask_del_mif)
        img_del_lif = img_tensor * mask_del_lif + baseline_img * (1 - mask_del_lif)
        img_ins_mif = img_tensor * mask_ins_mif + baseline_img * (1 - mask_ins_mif)
        img_ins_lif = img_tensor * mask_ins_lif + baseline_img * (1 - mask_ins_lif)
        
        # Get scores
        deletion_mif[step_idx] = get_score(img_del_mif)
        deletion_lif[step_idx] = get_score(img_del_lif)
        insertion_mif[step_idx] = get_score(img_ins_mif)
        insertion_lif[step_idx] = get_score(img_ins_lif)
    
    return {
        'deletion_mif': deletion_mif,
        'deletion_lif': deletion_lif,
        'insertion_mif': insertion_mif,
        'insertion_lif': insertion_lif,
    }


def _normalize_curve(curve: np.ndarray) -> np.ndarray:
    """Normalize curve to [0, 1] range."""
    min_val = curve.min()
    max_val = curve.max()
    if max_val > min_val:
        return (curve - min_val) / (max_val - min_val)
    return np.zeros_like(curve)


def compute_insertion_auc(curves: Dict[str, np.ndarray], normalize: bool = True) -> float:
    """
    Compute Area Under the Insertion curve (MIF).
    
    Higher is better - means important patches increase score faster.
    
    Args:
        curves: Dictionary from compute_insertion_deletion_curves
        normalize: Whether to normalize curve to [0, 1]
        
    Returns:
        AUC value (higher = better)
    """
    insertion = curves['insertion_mif']
    if normalize:
        insertion = _normalize_curve(insertion)
    
    # Compute AUC using trapezoidal rule
    x = np.linspace(0, 1, len(insertion))
    auc = np.trapz(insertion, x)
    return float(auc)


def compute_deletion_auc(curves: Dict[str, np.ndarray], normalize: bool = True) -> float:
    """
    Compute Area Under the Deletion curve (MIF).
    
    Lower is better - means removing important patches decreases score faster.
    
    Args:
        curves: Dictionary from compute_insertion_deletion_curves
        normalize: Whether to normalize curve to [0, 1]
        
    Returns:
        AUC value (lower = better)
    """
    deletion = curves['deletion_mif']
    if normalize:
        deletion = _normalize_curve(deletion)
    
    # Compute AUC using trapezoidal rule
    x = np.linspace(0, 1, len(deletion))
    auc = np.trapz(deletion, x)
    return float(auc)


def compute_aid(curves: Dict[str, np.ndarray], normalize: bool = True) -> float:
    """
    Compute AID (Area between Insertion/Deletion curves).
    
    AID = mean(LIF - MIF) for deletion curves.
    
    Higher AID indicates more faithful explanation:
    - Good explanation: LIF stays high, MIF drops fast → large gap
    - Bad explanation: LIF ≈ MIF → small gap
    
    Args:
        curves: Dictionary from compute_insertion_deletion_curves
        normalize: Whether to normalize curves to [0, 1]
        
    Returns:
        AID score (higher = better, more faithful)
    """
    del_mif = curves['deletion_mif']
    del_lif = curves['deletion_lif']
    
    if normalize:
        # Normalize both using same min/max (from full → empty)
        min_val = min(del_mif.min(), del_lif.min())
        max_val = max(del_mif.max(), del_lif.max())
        
        if max_val > min_val:
            del_mif = (del_mif - min_val) / (max_val - min_val)
            del_lif = (del_lif - min_val) / (max_val - min_val)
        else:
            del_mif = np.zeros_like(del_mif)
            del_lif = np.zeros_like(del_lif)
    
    # AID is the mean difference between LIF and MIF
    aid = np.mean(del_lif - del_mif)
    return float(aid)


def evaluate_explanation(
    attribution_map: np.ndarray,
    image: Image.Image,
    model: nn.Module,
    preprocess: Callable,
    device: torch.device,
    classifier: Optional[nn.Module] = None,
    target_class_idx: int = 0,
    n_steps: int = 50,
    use_absolute: bool = False,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics for an explanation.
    
    Args:
        attribution_map: 2D numpy array (grid_size x grid_size)
        image: Original PIL image
        model: CLIP model
        preprocess: Image preprocessing function
        device: Torch device
        classifier: Optional classifier model
        target_class_idx: Target class index
        n_steps: Number of evaluation steps
        use_absolute: If True, sort by |value| (for FIxLIP). Default False.
        
    Returns:
        Dictionary with metrics:
            - 'insertion_auc': Area under insertion curve (higher = better)
            - 'deletion_auc': Area under deletion curve (lower = better)
            - 'aid': Area between LIF and MIF curves (higher = better)
    """
    curves = compute_insertion_deletion_curves(
        attribution_map=attribution_map,
        image=image,
        model=model,
        preprocess=preprocess,
        device=device,
        classifier=classifier,
        target_class_idx=target_class_idx,
        n_steps=n_steps,
        use_absolute=use_absolute,
    )
    
    return {
        'insertion_auc': compute_insertion_auc(curves, normalize=True),
        'deletion_auc': compute_deletion_auc(curves, normalize=True),
        'aid': compute_aid(curves, normalize=True),
    }
