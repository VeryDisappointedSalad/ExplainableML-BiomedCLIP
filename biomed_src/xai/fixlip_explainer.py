import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Optional, Dict, Any, Union, Tuple
import sys
import os

FIXLIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "fixlip"))
if FIXLIP_PATH not in sys.path:
    sys.path.append(FIXLIP_PATH)

import src.fixlip
import src.utils

from .base import BASExAI
from ..fixlip_wrapper import OpenClipGame


class FIxLIPExplainer(BASExAI):
    """
    FIxLIP-based explainer that computes Banzhaf/Shapley interaction values
    for image-text pairs, returning a 2D attribution map for the image.
    """
    
    def __init__(
        self,
        model: nn.Module,
        preprocess: Any,
        device: torch.device,
        tokenizer: Any,
        id2label: Dict[int, str],
        budget: int = 2**17,
        max_order: int = 1,
        mode: str = "banzhaf",
        batch_size: int = 64,
        seed: int = 42,
    ):
        """
        Args:
            model: The CLIP model (e.g., base_model from open_clip).
            preprocess: CLIP preprocessing function.
            device: torch device.
            tokenizer: CLIP tokenizer.
            id2label: Dictionary mapping class indices to label strings.
            budget: Sampling budget for approximation (higher = more accurate).
            max_order: Max interaction order (1 = main effects only, 2 = pairwise).
            mode: "banzhaf" or "shapley".
            batch_size: Batch size for value function evaluation.
            seed: Random seed for reproducibility.
        """
        super().__init__(model, preprocess, device)
        self.tokenizer = tokenizer
        self.id2label = id2label
        self.budget = budget
        self.max_order = max_order
        self.mode = mode
        self.batch_size = batch_size
        self.seed = seed
    
    def _label_to_prompt(self, label: str) -> str:
        """Convert label to text prompt."""
        if "normality" in label.lower():
            return "a photo of a normal brain"
        return f"a photo of a {label.lower()}"
    
    def compute_iv(
        self,
        image: Union[Image.Image, torch.Tensor],
        target_class_idx: int,
        text_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> Tuple[Any, Any]:
        """
        Compute full InteractionValues for image-text pair.
        
        Args:
            image: PIL Image to explain.
            target_class_idx: Class index (used to generate text prompt).
            text_prompt: Optional custom text prompt (overrides id2label lookup).
            **kwargs: Override budget, max_order, mode.
            
        Returns:
            Tuple of (iv, game) where:
                - iv: shapiq.InteractionValues with all player values and interactions
                - game: OpenClipGame instance (needed for visualization)
        """
        budget = kwargs.get('budget', self.budget)
        max_order = kwargs.get('max_order', self.max_order)
        mode = kwargs.get('mode', self.mode)

        if text_prompt is None:
            label = self.id2label[target_class_idx]
            text_prompt = self._label_to_prompt(label)
        
        game = OpenClipGame(
            model=self.model,
            preprocess=self.preprocess,
            input_image=image,
            input_text=text_prompt,
            tokenizer=self.tokenizer,
            batch_size=self.batch_size
        )
        
        fixlip = src.fixlip.FIxLIP(
            n_players_image=game.n_players_image,
            n_players_text=game.n_players_text,
            max_order=max_order,
            mode=mode
        )
        
        src.utils.set_seed(self.seed)
        iv = fixlip.approximate_crossmodal(game, budget=budget)
        
        return iv, game
    
    def iv_to_attribution(self, iv: Any, game: Any, normalize: bool = True) -> np.ndarray:
        """
        Convert InteractionValues to 2D attribution map.
        
        Args:
            iv: shapiq.InteractionValues object.
            game: OpenClipGame instance.
            normalize: Whether to normalize to [0, 1]. Set False for evaluation
                       metrics to preserve sign information (positive = increases
                       similarity, negative = decreases similarity).
            
        Returns:
            2D numpy array (grid_size × grid_size). If normalize=True, values
            are in [0, 1]. If normalize=False, values are raw Shapley/Banzhaf values.
        """
        if iv.max_order > 1:
            iv_first = src.utils.convert_iv_to_first_order(iv)
        else:
            iv_first = iv
        
        image_values = np.array([
            iv_first.dict_values.get((i,), 0.0) 
            for i in range(game.n_players_image)
        ])
        
        grid_size = game.grid_size
        attribution_map = image_values.reshape(grid_size, grid_size)
        
        if normalize:
            attr_min, attr_max = attribution_map.min(), attribution_map.max()
            if attr_max > attr_min:
                attribution_map = (attribution_map - attr_min) / (attr_max - attr_min)
        
        return attribution_map
    
    def attribute(
        self,
        image: Union[Image.Image, torch.Tensor],
        target_class_idx: int,
        text_prompt: Optional[str] = None,
        return_full_iv: bool = False,
        normalize: bool = True,
        **kwargs: Any
    ) -> Union[np.ndarray, Tuple[np.ndarray, Any, Any]]:
        """
        Compute FIxLIP attribution map for the image.
        
        Args:
            image: PIL Image to explain.
            target_class_idx: Class index (used to generate text prompt).
            text_prompt: Optional custom text prompt (overrides id2label lookup).
            return_full_iv: If True, returns (attribution_map, iv, game) tuple.
            normalize: Whether to normalize to [0, 1]. Set False for evaluation
                       metrics to preserve sign information.
            **kwargs: Override budget, max_order, mode.
            
        Returns:
            2D numpy array (grid_size × grid_size) of attribution scores.
            If normalize=True (default), values are in [0, 1].
            If return_full_iv=True, returns tuple with (attribution_map, iv, game).
        """
        iv, game = self.compute_iv(image, target_class_idx, text_prompt, **kwargs)
        attribution_map = self.iv_to_attribution(iv, game, normalize=normalize)
        
        if return_full_iv:
            return attribution_map, iv, game
        return attribution_map
