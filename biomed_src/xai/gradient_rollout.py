import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Any, Union, List, Optional

from .base import BASExAI


def grad_rollout(
    attentions: List[torch.Tensor], 
    gradients: List[torch.Tensor], 
    discard_ratio: float
) -> np.ndarray:
    """
    Compute gradient-weighted attention rollout.
    
    Similar to attention rollout, but weights each attention map by its gradient
    with respect to the target class, making it class-specific.
    
    Args:
        attentions: List of attention tensors from each layer
        gradients: List of gradient tensors for each attention layer
        discard_ratio: Fraction of lowest attention values to discard
    
    Returns:
        2D numpy array (grid_size x grid_size) of class-specific attention
    """
    result = torch.eye(attentions[0].size(-1))
    
    with torch.no_grad():
        for attention, grad in zip(attentions, gradients):
            # Weight attention by gradient and average over heads
            attention_heads_fused = (attention * grad).mean(dim=1)
            
            # Keep only positive contributions (ReLU-like)
            attention_heads_fused = attention_heads_fused.clamp(min=0)

            # Discard lowest attention values
            flat = attention_heads_fused.view(attention_heads_fused.size(0), -1)
            _, indices = flat.topk(int(flat.size(-1) * discard_ratio), -1, largest=False)
            flat[0, indices] = 0

            # Add residual connection and normalize
            I = torch.eye(attention_heads_fused.size(-1))
            a = (attention_heads_fused + I) / 2
            a = a / a.sum(dim=-1, keepdim=True)
            
            result = torch.matmul(a, result)
    
    # Extract attention from CLS token to patches
    mask = result[0, 0, 1:]
    width = int(mask.size(-1) ** 0.5)
    mask = mask.reshape(width, width).numpy()
    
    # Normalize to [0, 1]
    if mask.max() > 0:
        mask = mask / mask.max()
    
    return mask


class GradientRollout(BASExAI):
    """
    Gradient-weighted Attention Rollout for Vision Transformers.
    
    Extends attention rollout by weighting attention maps with their gradients
    with respect to a target class, making it class-specific (like Grad-CAM).
    
    The gradient indicates which attention patterns are important for the 
    target class prediction.
    """
    
    def __init__(
        self,
        model: nn.Module,
        preprocess: Any,
        device: torch.device,
        discard_ratio: float = 0.9
    ):
        """
        Args:
            model: Vision Transformer model
            preprocess: Image preprocessing function
            device: torch device
            discard_ratio: Fraction of lowest attention values to discard
        """
        super().__init__(model, preprocess, device)
        self.discard_ratio = discard_ratio
        self.attentions: List[torch.Tensor] = []
        self.gradients: List[torch.Tensor] = []
        self.original_forwards = {}
    
    def _get_visual_encoder(self):
        """Get the visual encoder from model (handles both full CLIP and visual-only)."""
        if hasattr(self.model, 'visual'):
            return self.model.visual
        return self.model
    
    def _monkey_patch(self):
        """Monkey-patch attention modules to capture attention and gradients."""
        self.attentions = []
        self.gradients = []
        
        # Access the transformer blocks
        visual = self._get_visual_encoder()
        if hasattr(visual, 'trunk'):
            blocks = visual.trunk.blocks
        else:
            raise RuntimeError("Cannot find transformer blocks in model")
        
        def create_forward(original_attn, attn_list, grad_list):
            def custom_forward(x, *args, **kwargs):
                B, N, C = x.shape
                qkv = original_attn.qkv(x).reshape(B, N, 3, original_attn.num_heads, -1).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                attn = (q @ k.transpose(-2, -1)) * original_attn.scale
                attn = attn.softmax(dim=-1)
                
                # Retain gradient for backprop
                attn.retain_grad()
                attn_list.append(attn)
                
                # Apply dropout
                attn_dropped = original_attn.attn_drop(attn)
                
                x = (attn_dropped @ v).transpose(1, 2).reshape(B, N, C)
                x = original_attn.proj(x)
                x = original_attn.proj_drop(x)
                return x
            return custom_forward
        
        for i, block in enumerate(blocks):
            self.original_forwards[i] = block.attn.forward
            block.attn.forward = create_forward(block.attn, self.attentions, self.gradients)
    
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
        target_class_idx: int = 0,
        text_query: Optional[str] = None,
        tokenizer: Optional[Any] = None,
        **kwargs: Any
    ) -> np.ndarray:
        """
        Compute gradient-weighted attention rollout.
        
        For CLIP models, can use either:
        - target_class_idx for classifier-based attribution
        - text_query + tokenizer for similarity-based attribution
        
        Args:
            image: Input image (PIL or tensor)
            target_class_idx: Target class for gradient computation
            text_query: Optional text for CLIP similarity attribution
            tokenizer: Required if text_query is provided
            **kwargs: Override discard_ratio
            
        Returns:
            2D numpy array (grid_size x grid_size), normalized to [0, 1]
        """
        discard_ratio = kwargs.get('discard_ratio', self.discard_ratio)
        
        # Preprocess image
        if isinstance(image, Image.Image):
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        else:
            input_tensor = image.to(self.device)
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
        
        input_tensor.requires_grad = True
        
        self._monkey_patch()
        
        try:
            self.model.zero_grad()
            
            # Compute target score
            if text_query and tokenizer and hasattr(self.model, 'encode_image'):
                # CLIP similarity-based attribution
                tokens = tokenizer([text_query]).to(self.device)
                
                img_feat = self.model.encode_image(input_tensor)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                
                with torch.no_grad():
                    txt_feat = self.model.encode_text(tokens)
                    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                
                score = (img_feat * txt_feat).sum()
            else:
                # Classifier-based attribution
                output = self.model(input_tensor)
                score = output[:, target_class_idx].sum()
            
            # Backward pass to get gradients
            score.backward()
            
            if len(self.attentions) == 0:
                raise RuntimeError("No attention weights captured. Check model architecture.")
            
            # Collect gradients from retained tensors
            gradients = [attn.grad.detach().cpu() for attn in self.attentions]
            attentions_cpu = [attn.detach().cpu() for attn in self.attentions]
            
            attribution_map = grad_rollout(attentions_cpu, gradients, discard_ratio)
            
        finally:
            self._restore_forwards()
        
        return attribution_map
