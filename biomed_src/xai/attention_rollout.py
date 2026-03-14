import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Any, Union, List

from .base import BASExAI


def rollout(attentions: List[torch.Tensor], discard_ratio: float, head_fusion: str) -> np.ndarray:
    """
    Compute attention rollout through all transformer layers.
    
    Attention rollout multiplies attention matrices through layers, accounting for
    residual connections by adding identity matrix and re-normalizing.
    
    Args:
        attentions: List of attention tensors from each layer, shape (B, heads, N, N)
        discard_ratio: Fraction of lowest attention values to discard (0.0-1.0)
        head_fusion: How to fuse attention heads ("mean", "max", "min")
    
    Returns:
        2D numpy array (grid_size x grid_size) of attention from CLS to patches
    """
    result = torch.eye(attentions[0].size(-1))
    
    with torch.no_grad():
        for attention in attentions:
            # Fuse attention heads
            if head_fusion == "mean":
                attention_heads_fused = attention.mean(dim=1)
            elif head_fusion == "max":
                attention_heads_fused = attention.max(dim=1)[0]
            elif head_fusion == "min":
                attention_heads_fused = attention.min(dim=1)[0]
            else:
                raise ValueError(f"Head fusion '{head_fusion}' not supported. Use mean/max/min.")

            # Discard lowest attention values (except CLS token)
            flat = attention_heads_fused.view(attention_heads_fused.size(0), -1)
            _, indices = flat.topk(int(flat.size(-1) * discard_ratio), -1, largest=False)
            indices = indices[indices != 0]
            flat[0, indices] = 0

            # Add residual connection (identity) and normalize
            I = torch.eye(attention_heads_fused.size(-1))
            a = (attention_heads_fused + I) / 2
            a = a / a.sum(dim=-1, keepdim=True)

            result = torch.matmul(a, result)
    
    # Extract attention from CLS token to image patches (skip CLS itself)
    mask = result[0, 0, 1:]
    width = int(mask.size(-1) ** 0.5)
    mask = mask.reshape(width, width).numpy()
    
    # Normalize to [0, 1]
    if mask.max() > 0:
        mask = mask / mask.max()
    
    return mask


class AttentionRollout(BASExAI):
    """
    Attention Rollout for Vision Transformers.
    
    Computes a class-agnostic attention map by propagating attention through
    all transformer layers, accounting for residual connections.
    
    Reference: Abnar et al., "Quantifying Attention Flow in Transformers" - 2020
    """
    
    def __init__(
        self,
        model: nn.Module,
        preprocess: Any,
        device: torch.device,
        head_fusion: str = "mean",
        discard_ratio: float = 0.9
    ):
        """
        Args:
            model: Vision Transformer model (e.g., BiomedCLIP visual encoder)
            preprocess: Image preprocessing function
            device: torch device
            head_fusion: How to fuse attention heads ("mean", "max", "min")
            discard_ratio: Fraction of lowest attention values to discard
        """
        super().__init__(model, preprocess, device)
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        self.attentions: List[torch.Tensor] = []
        self.original_forwards = {}
        
    def _get_visual_encoder(self):
        """Get the visual encoder from model (handles both full CLIP and visual-only)."""
        if hasattr(self.model, 'visual'):
            return self.model.visual
        return self.model
    
    def _monkey_patch(self):
        """Monkey-patch attention modules to capture attention weights."""
        self.attentions = []
        
        # Access the transformer blocks - works for BiomedCLIP/OpenCLIP
        visual = self._get_visual_encoder()
        if hasattr(visual, 'trunk'):
            blocks = visual.trunk.blocks
        else:
            raise RuntimeError("Cannot find transformer blocks in model")
        
        def create_forward(original_attn, attn_list):
            def custom_forward(x, *args, **kwargs):
                B, N, C = x.shape
                qkv = original_attn.qkv(x).reshape(B, N, 3, original_attn.num_heads, -1).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                attn = (q @ k.transpose(-2, -1)) * original_attn.scale
                attn = attn.softmax(dim=-1)
                
                # Capture attention weights
                attn_list.append(attn.detach().cpu())
                
                # Apply dropout if in training mode
                attn = original_attn.attn_drop(attn)
                
                x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                x = original_attn.proj(x)
                x = original_attn.proj_drop(x)
                return x
            return custom_forward
        
        for i, block in enumerate(blocks):
            self.original_forwards[i] = block.attn.forward
            block.attn.forward = create_forward(block.attn, self.attentions)
    
    def _restore_forwards(self):
        """Restore original forward methods."""
        visual = self._get_visual_encoder()
        if not hasattr(visual, 'trunk'):
            return
        blocks = visual.trunk.blocks
            
        for i, original_forward in self.original_forwards.items():
            blocks[i].attn.forward = original_forward
        self.original_forwards = {}
    
    def attribute(
        self,
        image: Union[Image.Image, torch.Tensor],
        target_class_idx: int = 0,  # Ignored - attention rollout is class-agnostic
        **kwargs: Any
    ) -> np.ndarray:
        """
        Compute attention rollout attribution map.
        
        Note: target_class_idx is ignored as attention rollout is class-agnostic.
        
        Args:
            image: Input image (PIL or tensor)
            target_class_idx: Ignored (kept for interface compatibility)
            **kwargs: Override head_fusion, discard_ratio
            
        Returns:
            2D numpy array (grid_size x grid_size), normalized to [0, 1]
        """
        head_fusion = kwargs.get('head_fusion', self.head_fusion)
        discard_ratio = kwargs.get('discard_ratio', self.discard_ratio)
        
        # Preprocess image
        if isinstance(image, Image.Image):
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        else:
            input_tensor = image.to(self.device)
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
        
        # Monkey-patch and run forward pass
        self._monkey_patch()
        
        try:
            with torch.no_grad():
                # For CLIP models, use encode_image
                if hasattr(self.model, 'encode_image'):
                    _ = self.model.encode_image(input_tensor)
                else:
                    _ = self.model(input_tensor)
            
            if len(self.attentions) == 0:
                raise RuntimeError("No attention weights captured. Check model architecture.")
            
            attribution_map = rollout(self.attentions, discard_ratio, head_fusion)
            
        finally:
            self._restore_forwards()
        
        return attribution_map
