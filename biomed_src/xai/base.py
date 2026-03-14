import torch
import numpy as np
from abc import ABC, abstractmethod

class BASExAI(ABC):

    def __init__(self, model, preprocess, device):
        self.model = model
        self.preprocess = preprocess
        self.device = device

    @abstractmethod
    def attribute(self, image, target_class_idx, **kwargs):
    
        '''
        Should return 2D np.array of some scores. 
        '''
        pass


    