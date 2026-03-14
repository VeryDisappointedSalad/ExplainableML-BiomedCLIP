import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from typing import List, Any, Union, Dict

from .base import BASExAI

class CheferAttribution(BASExAI):

    """
    A maybe bad implementation of Cehher's Transformer Interpretability Beyond Attention Visualization
    https://arxiv.org/pdf/2012.09838
    """


    def __init__(self, model: nn.Module, preprocess: Any, device: torch.device):
        super().__init__(model, preprocess, device)
        self.attentions: List[torch.Tensor] = []
        self.gradients: List[torch.Tensor] = []
        self.original_forwards: Dict[int, Any] = {}

    def _monkey_patch(self):

        blocks = self.model.visual.trunk.blocks

        def create_forward(original_attn):

            def custom_forward(x, *args, **kwargs): # *args and **kwargs because of bad programming reasons

                B, N, C = x.shape
                qkv = original_attn.qkv(x).reshape(B, N, 3, original_attn.num_heads, -1).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                attn = (q @ k.transpose(-2, -1)) * original_attn.scale
                attn = attn.softmax(dim=-1)
                
                # retain A and its gradient
                attn.retain_grad()
                self.attentions.append(attn)
                
                x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                x = original_attn.proj(x)
                return x
            return custom_forward

        for i, block in enumerate(blocks):
            self.original_forwards[i] = block.attn.forward
            block.attn.forward = create_forward(block.attn)

    def remove_hooks(self):

        blocks = self.model.visual.trunk.blocks
        for i, block in enumerate(blocks):
            block.attn.forward = self.original_forwards[i]

    def attribute(self, image: Union[torch.Tensor, Image.Image], text_query: str, tokenizer: Any) -> np.ndarray:

        """
        Attributes the similarity score between image and text.
        """

        self.attentions = []
        self._monkey_patch()
        
        img_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        text_tokens = tokenizer([text_query]).to(self.device)
        
        # forward pass similarity
        img_feat = self.model.encode_image(img_tensor)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        
        txt_feat = self.model.encode_text(text_tokens)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        
        similarity = (img_feat * txt_feat).sum()
        
        # backward pass ----> d(Similarity)/dA
        self.model.zero_grad()
        similarity.backward(retain_graph=True)
        
        self.gradients = [a.grad.detach() for a in self.attentions]
        self.attentions = [a.detach() for a in self.attentions]

        # relevance R += weightR from paper
        num_tokens = self.attentions[0].shape[-1]
        R = torch.eye(num_tokens).to(self.device).unsqueeze(0)
        for attn, grad in zip(self.attentions, self.gradients):
            weights = (grad * attn).clamp(min=0).mean(dim=1)
            R = R + torch.bmm(weights, R)

        self.remove_hooks()
        heatmap = R[0, 0, 1:].reshape(14, 14).detach().cpu().numpy()
        return (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)