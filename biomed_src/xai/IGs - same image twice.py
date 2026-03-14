import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Optional, Union, Any
from .base import BASExAI

class IntegratedGradients(BASExAI):
    def __init__(
        self, 
        model: nn.Module, 
        preprocess: Any, 
        device: torch.device,
        n_steps: int = 50
    ):
        """
        Args:
            model: BiomedCLIPClassifier (LightningModule).
            preprocess: The CLIP preprocess function.
            device: Current torch device (cuda/cpu).
            n_steps: Number of integration steps (higher = more accurate).
        """
        super().__init__(model, preprocess, device)
        self.n_steps: int = n_steps

    def attribute(
        self, 
        image: Union[torch.Tensor, Image.Image], 
        target_class_idx: int, 
        baseline: Optional[torch.Tensor] = None,
        **kwargs: Any
    ) -> np.ndarray:

        #image is preprocessed and on correct device
        if isinstance(image, Image.Image):
            input_tensor: torch.Tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        else:
            input_tensor: torch.Tensor = image.to(self.device)
            
        input_tensor.requires_grad = True
        
        # black image as baseline
        if baseline is None:
            baseline = torch.zeros_like(input_tensor).to(self.device)
        
        # steps along the path
        # shape (n_steps + 1, C, H, W)
        alphas: torch.Tensor = torch.linspace(0, 1, self.n_steps + 1).to(self.device)

        # reshape alphas for broadcasting: (n_steps + 1, 1, 1, 1)
        alphas = alphas[:, None, None, None]
        path_inputs: torch.Tensor = baseline + alphas * (input_tensor - baseline)
        
        # calculate gradients
        total_grads: torch.Tensor = torch.zeros_like(input_tensor)
        batch_size: int = kwargs.get('batch_size', 8) # Low batch size for TITAN V memory # that's the card I rented on Entropy, memory issues xd

        for i in range(0, len(path_inputs), batch_size):
            batch: torch.Tensor = path_inputs[i : i + batch_size].detach()
            batch.requires_grad = True
            
            # Forward pass through BiomedCLIPClassifier.forward
            logits: torch.Tensor = self.model(batch)
            
            # logits for target class
            score: torch.Tensor = logits[:, target_class_idx]
            
            self.model.zero_grad()
            # Calculate gradients of score w.r.t the batch of images
            grads: torch.Tensor = torch.autograd.grad(
                score.sum(), batch, retain_graph=False
            )[0]
            
            total_grads += grads.sum(dim=0, keepdim=True)

        #  (input - baseline) * average_gradient
        avg_grads: torch.Tensor = total_grads / (self.n_steps + 1)
        integrated_gradients: torch.Tensor = (input_tensor - baseline) * avg_grads
        
        # sum across color channels (C) to get a 2D map
        attribution_map: torch.Tensor = integrated_gradients.detach().cpu().squeeze(0).sum(dim=0)
        
        attribution_map = torch.abs(attribution_map)
        
        # min max to [0, 1] for plotting
        attr_min, attr_max = attribution_map.min(), attribution_map.max()
        if attr_max > attr_min:
            attribution_map = (attribution_map - attr_min) / (attr_max - attr_min)
            
        return attribution_map.numpy()