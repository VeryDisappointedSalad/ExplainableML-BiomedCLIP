from copy import deepcopy
import torch
import numpy as np
import sys
import os
from tqdm.auto import tqdm

# Ensure fixlip is in path
FIX_LIP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "third_party", "fixlip"))
if FIX_LIP_PATH not in sys.path:
    sys.path.append(FIX_LIP_PATH)

import src.game_huggingface
from shapiq import Game

class OpenClipGame(src.game_huggingface.VisionLanguageGame):
    def __init__(self, model, tokenizer, preprocess, input_image, input_text, batch_size=1):
        self.model = model
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        self.input_image = input_image
        self.input_text = input_text
        self.batch_size = batch_size
        self.model_type = "clip" 

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # OpenCLIP specific attributes
        if hasattr(model.visual, 'image_size'):
            img_size = model.visual.image_size
        elif hasattr(model.visual, 'input_resolution'):
            img_size = model.visual.input_resolution
        else:
            img_size = 224
        self.image_size = img_size[0] if isinstance(img_size, (list, tuple)) else img_size

        if hasattr(model.visual, 'patch_size'):
            p_size = model.visual.patch_size
        elif hasattr(model.visual, 'trunk') and hasattr(model.visual.trunk, 'patch_embed'):
            p_size = model.visual.trunk.patch_embed.patch_size
        else:
            p_size = 16
        self.patch_size = p_size[0] if isinstance(p_size, (list, tuple)) else p_size
            
        self.n_channels = 3
        self.grid_size = self.image_size // self.patch_size
        self.n_players_image = self.grid_size ** 2
        
        # Tokenize text
        self.tokens = self.tokenizer([input_text])
        self.n_players_text = self.tokens.count_nonzero().item() - 2 # Exclude BOS/EOS
        
        # Get normalization values
        coalitions = np.zeros((2, self.n_players_image + self.n_players_text), dtype=bool)
        coalitions[1, :] = True
        game_output = self.value_function(coalitions=coalitions)
        self.empty_value = float(game_output[0])
        self.full_value = float(game_output[1])

        # Initialize base shapiq.Game (skipping VisionLanguageGame.__init__ to avoid HF-specific setup)
        Game.__init__(self, 
            n_players=self.n_players_image + self.n_players_text,
            normalize=True,
            normalization_value=self.empty_value,
        )

    @property
    def inputs(self):
        """Native support for both dict access and .tokens() method"""
        # Get the processed tensors
        inputs_dict = self._processor_function([self.input_image], [self.input_text])
        
        # Create a dict-like object that also has a .tokens() method
        class InputsWrapper(dict):
            def tokens(_self):
                # Access the internal tokenizer correctly
                if hasattr(self.tokenizer, 'tokenizer'):
                    return [self.tokenizer.tokenizer.decode([t]).strip() for t in self.tokens[0]]
                return [self.tokenizer.decode([t]).strip() for t in self.tokens[0]]
        
        return InputsWrapper(inputs_dict)

    def _processor_function(self, images, texts):
        pixel_values = torch.stack([self.preprocess(img) for img in images])
        input_ids = self.tokenizer(texts)
        return {"pixel_values": pixel_values, "input_ids": input_ids}

    def value_function(self, coalitions, batch_size=None):
        if batch_size is None: batch_size = self.batch_size 
        n_coalitions = coalitions.shape[0]
        coalitions_image = torch.from_numpy(coalitions[:, :self.n_players_image])
        coalitions_text = torch.from_numpy(coalitions[:, self.n_players_image:])
        
        text_masks = torch.cat([
            torch.ones(n_coalitions, 1), 
            coalitions_text, 
            torch.ones(n_coalitions, self.tokens.shape[1] - self.n_players_text - 1)
        ], dim=1).int()
        
        image_masks = self._generate_image_binary_mask(coalitions_image)
        base_inputs = self._processor_function([self.input_image], [self.input_text])
        
        results = []
        for i in range(0, n_coalitions, batch_size):
            size = min(batch_size, n_coalitions - i)
            p_vals = (base_inputs['pixel_values'].repeat(size, 1, 1, 1) * image_masks[i:i+size]).to(self.device)
            i_ids = (base_inputs['input_ids'].repeat(size, 1) * text_masks[i:i+size]).to(self.device)
            with torch.no_grad():
                img_feat, txt_feat, scale = self.model(p_vals, i_ids)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                logits = (img_feat * txt_feat).sum(dim=-1) * scale
                results.append(logits.cpu())
        return torch.cat(results).numpy()

    def value_function_crossmodal(self, coalitions_image, coalitions_text, batch_size=None):
        if batch_size is None: batch_size = self.batch_size 
        n_coalitions_image = coalitions_image.shape[0]
        n_coalitions_text = coalitions_text.shape[0]

        text_masks = torch.cat([
            torch.ones(n_coalitions_text, 1), 
            torch.from_numpy(coalitions_text), 
            torch.ones(n_coalitions_text, self.tokens.shape[1] - self.n_players_text - 1)
        ], dim=1).int()

        image_masks = self._generate_image_binary_mask(torch.from_numpy(coalitions_image))
        base_inputs = self._processor_function([self.input_image], [self.input_text])
        
        all_img_feats = []
        for i in tqdm(range(0, n_coalitions_image, batch_size), desc="Encoding Images", leave=False):
            size = min(batch_size, n_coalitions_image - i)
            p_vals = (base_inputs['pixel_values'].repeat(size, 1, 1, 1) * image_masks[i:i+size]).to(self.device)
            with torch.no_grad():
                img_feat = self.model.encode_image(p_vals)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                all_img_feats.append(img_feat)
        img_feats = torch.cat(all_img_feats)

        all_txt_feats = []
        for i in tqdm(range(0, n_coalitions_text, batch_size), desc="Encoding Text", leave=False):
            size = min(batch_size, n_coalitions_text - i)
            i_ids = (base_inputs['input_ids'].repeat(size, 1) * text_masks[i:i+size]).to(self.device)
            with torch.no_grad():
                txt_feat = self.model.encode_text(i_ids)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                all_txt_feats.append(txt_feat)
        txt_feats = torch.cat(all_txt_feats)

        with torch.no_grad():
            logit_scale = self.model.logit_scale.exp()
            logits = logit_scale * img_feats @ txt_feats.t()
        return logits.cpu().numpy()
