import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Optional, Union, Any
from .base import BASExAI

class IntegratedGradients(BASExAI):
    def __init__(self, model: nn.Module, preprocess: Any, device: torch.device, n_steps: int = 50):
        super().__init__(model, preprocess, device)
        self.n_steps: int = n_steps

    def attribute(
        self, 
        image: Union[torch.Tensor, Image.Image], 
        target_class_idx: int = 0,
        text_query: Optional[str] = None, 
        tokenizer: Optional[Any] = None,  
        **kwargs: Any
    ) -> np.ndarray:
        
        # inputs
        input_tensor = self.preprocess(image).unsqueeze(0).to(self.device) if isinstance(image, Image.Image) else image.to(self.device)
        input_tensor.requires_grad = True
        baseline = torch.zeros_like(input_tensor).to(self.device)
        
        # linear interpolation from black to image, the walking alphas path
        alphas = torch.linspace(0, 1, self.n_steps + 1).to(self.device)[:, None, None, None]
        path_inputs = baseline + alphas * (input_tensor - baseline)
        
        total_grads = torch.zeros_like(input_tensor)
        batch_size = kwargs.get('batch_size', 8)

        # precompute text features for Similarity Attribution
        txt_feat = None
        if text_query and tokenizer:
            tokens = tokenizer([text_query]).to(self.device)
            with torch.no_grad():

                # use the base_model/classifier.visual directly
                txt_feat = self.model.encode_text(tokens)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

        # integration Loop, its integrated gradients after all. Here integration like in Hw3? HW4? Its just a mean of differences, like discrete 
        # Riemann approx for integral, idk how to approx it better. Trapezoids? 

        for i in range(0, len(path_inputs), batch_size):
            batch = path_inputs[i : i + batch_size].detach()
            batch.requires_grad = True
            
            if txt_feat is not None:
                # ATTRIBUTE SIMILARITY
                img_feat = self.model.encode_image(batch)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                score = (img_feat * txt_feat).sum(dim=-1)
            else:
                # ATTRIBUTE CLASSIFIER
                logits = self.model(batch)
                score = logits[:, target_class_idx]
            
            self.model.zero_grad()
            grads = torch.autograd.grad(score.sum(), batch)[0]
            total_grads += grads.sum(dim=0, keepdim=True)

        # (Input - Baseline) * Average Gradient
        avg_grads = total_grads / (self.n_steps + 1)
        integrated_gradients = (input_tensor - baseline) * avg_grads
        attribution_map = integrated_gradients.detach().cpu().squeeze(0).sum(dim=0).abs()
        
        # normalization
        attr_min, attr_max = attribution_map.min(), attribution_map.max()
        if attr_max > attr_min:
            attribution_map = (attribution_map - attr_min) / (attr_max - attr_min)
            
        return attribution_map.numpy()