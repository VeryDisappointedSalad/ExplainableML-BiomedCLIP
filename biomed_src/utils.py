import torch
import numpy as np
import random
import os

def set_seed(seed: int):
    """Set all seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def denormalize(img, mean, std):
    """Denormalize a tensor image with mean and standard deviation."""
    if isinstance(mean, list):
        mean = torch.tensor(mean).view(-1, 1, 1)
    if isinstance(std, list):
        std = torch.tensor(std).view(-1, 1, 1)
    
    # Move mean and std to the same device as img
    mean = mean.to(img.device)
    std = std.to(img.device)
    
    return img * std + mean

