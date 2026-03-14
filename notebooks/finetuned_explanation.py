####################################
#Libraries
####################################

import torch
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm
from typing import Tuple, List, Optional
import sys
import os

# The now directory
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

# For plotting
plots_dir = os.path.join(current_dir, "Plots")
os.makedirs(plots_dir, exist_ok=True)

sys.path.append(project_root)
sys.path.append(os.path.join(project_root, "third_party/fixlip"))

import src.utils
import src.plot

from biomed_src.dataset import load_brain_tumor_dataset, create_split
from biomed_src.model import BiomedCLIPClassifier
from biomed_src.train_utils import BrainTumorDataModule

# xAI methods
from biomed_src.xai.integrated_gradients import IntegratedGradients
from biomed_src.xai.chefer import CheferAttribution
from biomed_src.xai.fixlip_explainer import FIxLIPExplainer
from biomed_src.xai.attention_rollout import AttentionRollout
from biomed_src.xai.gradient_rollout import GradientRollout

from open_clip import create_model_from_pretrained, get_tokenizer

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Set random seeds for reproducibility
pl.seed_everything(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

####################################
#Load validation dataset
####################################

print("Loading dataset...")
full_dataset = load_brain_tumor_dataset()
splits = create_split(full_dataset, random_state=42)
val_dataset = splits['validation']

unique_labels = sorted(list(set(full_dataset["labels"])))
label2id = {label: idx for idx, label in enumerate(unique_labels)}
id2label = {idx: label for label, idx in label2id.items()}

num_classes = len(unique_labels)

print(f"\nValidation samples: {len(val_dataset)}")
print(f"Labels: {unique_labels}")

####################################
#Training metrics
####################################

DIR_INDEX = 'shared_ckpt'

log_dir = os.path.join(project_root, "lightning_logs/biomedclip_brain_tumor", DIR_INDEX) # Path to the fine-tuning run
metrics_path = os.path.join(log_dir, "metrics.csv")

if os.path.exists(metrics_path):
    metrics = pd.read_csv(metrics_path)
    train_metrics = metrics[metrics['train_loss'].notna()]
    val_metrics = metrics[metrics['val_loss'].notna()]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss
    ax1.plot(train_metrics['step'], train_metrics['train_loss'], label='Train Loss', marker='o', markersize=2)
    ax1.plot(val_metrics['step'], val_metrics['val_loss'], label='Val Loss', marker='s')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy
    ax2.plot(train_metrics['step'], train_metrics['train_acc'] * 100, label='Train Acc', marker='o', markersize=2)
    ax2.plot(val_metrics['step'], val_metrics['val_acc'] * 100, label='Val Acc', marker='s')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'Loss.png'))
    plt.close()
else:
    print(f"Metrics file not found at {metrics_path}")

####################################
#Load models
####################################

model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
checkpoint_path = os.path.join(project_root, "checkpoints", DIR_INDEX, "best.ckpt") # Path to the fine-tuned model

print(f"Loading base BiomedCLIP model: {model_id}")
base_model, preprocess = create_model_from_pretrained(model_id)
base_model = base_model.to(device).eval()
tokenizer = get_tokenizer(model_id)

# Load a SECOND copy for the fine-tuned classifier (they share visual encoder reference!)
print(f"Loading separate model for fine-tuned classifier...")
ft_clip_model, _ = create_model_from_pretrained(model_id)

print(f"Loading fine-tuned classifier from: {checkpoint_path}")
classifier = BiomedCLIPClassifier.load_from_checkpoint(
    checkpoint_path, 
    clip_model=ft_clip_model,  # Use separate model instance
    num_classes=len(unique_labels)
).to(device).eval()

print("Models loaded successfully!")

####################################
#Evaluate and visualize results
####################################

data_module = BrainTumorDataModule(
    train_dataset=None,
    val_dataset=val_dataset,
    preprocess=preprocess,
    label2id=label2id,
    batch_size=16,
    num_workers=0
)
val_loader = data_module.val_dataloader()


# Get predictions on validation set
all_preds = []
all_labels = []


with torch.no_grad():
    for batch in tqdm(val_loader, desc='Evaluating'):
        
        images = batch["pixel_values"].to(device)
        logits = classifier(images)
        preds = torch.argmax(logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["labels"].numpy())

# Calculate metrics
accuracy = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average='weighted')

print(f"\nFinal Validation Metrics:")
print(f"  Accuracy: {accuracy * 100:.2f}%")
print(f"  F1 Score (weighted): {f1:.4f}")
print(f"\nClassification Report:")
print(classification_report(
    all_labels, 
    all_preds, 
    target_names=[id2label[i] for i in range(num_classes)]
))

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=[id2label[i] for i in range(num_classes)],
    yticklabels=[id2label[i] for i in range(num_classes)]
)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'ConfusionMatrix.png'))
plt.close()

####################################
#FIxLIP Explanations: Before vs After Fine-tuning
####################################

def get_fixlip_explainer(model: nn.Module, budget: int = 2**17) -> FIxLIPExplainer:
    """Creates a FIxLIP explainer for a specific model."""
    return FIxLIPExplainer(
        model=model,
        preprocess=preprocess,
        device=device,
        tokenizer=tokenizer,
        id2label=id2label,
        budget=budget,
        max_order=1,
        mode="banzhaf",
        batch_size=64,
        seed=42
    )

def plot_fixlip_iv(
    image: Image.Image,
    iv,
    game,
    title: str,
    index: int,
    suffix: str
) -> None:
    """
    Visualizes single FIxLIP IV explanation with text + interactions.
    """
    image_mean = (0.48145466, 0.4578275, 0.40821073)
    image_std = (0.26862954, 0.26130258, 0.27577711)
    img_tensor = preprocess(image)
    img_denorm = src.utils.denormalize(img_tensor, mean=image_mean, std=image_std).permute(1, 2, 0).numpy()
    
    text_tokens = game.inputs.tokens()[1:-1]
    text_tokens = [t.replace('</w>', '') for t in text_tokens][:game.n_players_text]
    
    src.plot.plot_image_and_text_together(
        img=img_denorm,
        text=text_tokens,
        image_players=list(range(game.n_players_image)),
        iv=iv,
        plot_interactions=True,
        top_k=10,
        show=False,
        figsize=(7, 5)
    )
    plt.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout(pad=0.15)
    plt.savefig(os.path.join(plots_dir, f'FIxLIP_IV_{suffix}_{index}.png'), dpi=150)
    plt.close()

def combine_iv_plots_side_by_side(index: int, label: str) -> None:
    """
    Combines Base and FineTuned IV plots into a single side-by-side image.
    """
    base_path = os.path.join(plots_dir, f'FIxLIP_IV_Base_{index}.png')
    ft_path = os.path.join(plots_dir, f'FIxLIP_IV_FineTuned_{index}.png')
    
    img_base = Image.open(base_path)
    img_ft = Image.open(ft_path)
    
    # Create combined image
    total_width = img_base.width + img_ft.width
    max_height = max(img_base.height, img_ft.height)
    
    combined = Image.new('RGB', (total_width, max_height), color='white')
    combined.paste(img_base, (0, 0))
    combined.paste(img_ft, (img_base.width, 0))
    
    combined.save(os.path.join(plots_dir, f'FIxLIP_IV_SideBySide_{index}.png'))
    print(f"    Saved: FIxLIP_IV_SideBySide_{index}.png")

def compare_fixlip_explanations(
    sample: dict,
    budget: int = 2**17,
    index: int = 0
) -> None:
    """Compare FIxLIP explanations between base and fine-tuned models."""
    image = sample['image']
    label = sample['labels']
    target_idx = label2id[label]
    
    text = f"a photo of a {label.lower()}"
    if "normality" in text:
        text = "a photo of a normal brain"
        
    print(f"\nSample Label: {label} | Query: '{text}'")
    
    # Before fine-tuning (base model)
    print("  - Explaining base model with FIxLIP...")
    explainer_base = get_fixlip_explainer(base_model, budget=budget)
    iv_base, game_base = explainer_base.compute_iv(image, target_idx)
    attr_base = explainer_base.iv_to_attribution(iv_base, game_base)
    
    # After fine-tuning (swap backbone temporarily)
    print("  - Explaining fine-tuned backbone with FIxLIP...")
    original_visual = base_model.visual
    base_model.visual = classifier.visual
    explainer_ft = get_fixlip_explainer(base_model, budget=budget)
    iv_ft, game_ft = explainer_ft.compute_iv(image, target_idx)
    attr_ft = explainer_ft.iv_to_attribution(iv_ft, game_ft)
    base_model.visual = original_visual  # Restore
    
    # IV visualizations (detailed with text + interactions)
    plot_fixlip_iv(image, iv_base, game_base, f"FIxLIP Base: {label}", index, "Base")
    plot_fixlip_iv(image, iv_ft, game_ft, f"FIxLIP Fine-tuned: {label}", index, "FineTuned")
    combine_iv_plots_side_by_side(index, label)
    
    # Heatmap comparison
    plot_side_by_side(image, attr_base, attr_ft, label, index, method_name="FIxLIP")


####################################
# Generic Side-by-Side Comparison Plot
####################################

def plot_side_by_side(
    img: Image.Image, 
    attr_base: np.ndarray, 
    attr_ft: np.ndarray, 
    label: str, 
    index: int,
    method_name: str
) -> None:
    
    """Visualizes IG heatmaps with proper alignment and visible labels."""

    image_mean: Tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
    image_std: Tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)
    
    img_tensor: torch.Tensor = preprocess(img)
    img_actual: np.ndarray = src.utils.denormalize(
        img_tensor, mean=image_mean, std=image_std
    ).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6)) 
    
    titles: List[str] = [f"Input: {label}", f"{method_name}: Base", f"{method_name}: Fine-tuned"]
    data: List[Optional[np.ndarray]] = [None, attr_base, attr_ft]

    for i, (ax, attr, title) in enumerate(zip(axes, data, titles)):
        ax.imshow(img_actual)
        if attr is not None:
            
            ax.imshow(attr, cmap='jet', alpha=0.5, interpolation='bilinear')
        
        ax.set_title(title, fontsize=14, pad=15) # padding because some weird errors with titles and using bilinear interpolation
        ax.axis('off')
    
    
    plt.tight_layout()

    # to remove some weird spacing error on top
    fig.subplots_adjust(top=0.88) 

    plt.savefig(
        os.path.join(plots_dir, f'{method_name}_Comparison_{index}.png'),
        bbox_inches='tight',
        dpi=150
    )
    plt.close()



####################################
#Run comparison on samples
####################################

# THE CORE LOGIC
#num_samples = 10
#indices = np.random.choice(len(val_dataset), num_samples, replace=False)
#
#for idx in indices:
#    compare_explanations(val_dataset[int(idx)], budget=2**17, index = idx)
# IS THIS


num_samples: int = 10
indices: np.ndarray = np.random.choice(len(val_dataset), num_samples, replace=False)

for idx in indices:

    sample: dict = val_dataset[int(idx)]
    image: Image.Image = sample['image']
    label: str = sample['labels']
    target_idx: int = label2id[label]
    
    ############
    # FIxLIP
    ############
    compare_fixlip_explanations(sample, budget=2**17, index=idx)

    ############
    # IGs
    ############
    print(f"  - Running IG for sample {idx}...")
    text_query = f"a photo of a {label.lower()}"
    
    for param in base_model.parameters():
        param.requires_grad = True

    # Base model pass
    ig_engine = IntegratedGradients(base_model, preprocess, device)
    attr_base = ig_engine.attribute(image, text_query=text_query, tokenizer=tokenizer)
    
    # Fine-tuned pass (swap backbone)
    original_visual = base_model.visual
    base_model.visual = classifier.visual
    attr_ft = ig_engine.attribute(image, text_query=text_query, tokenizer=tokenizer)
    base_model.visual = original_visual  # Restore
    
    plot_side_by_side(image, attr_base, attr_ft, label, idx, method_name="IG")

    ###########
    # Chefer
    ###########
    print(f"  - Running Chefer for sample {idx}...")
    
    for param in classifier.visual.parameters():
        param.requires_grad = True
    for param in base_model.visual.parameters():
        param.requires_grad = True

    with torch.set_grad_enabled(True):
        text_query = f"a photo of a {label.lower()}"
        
        # Base model
        chefer_base = CheferAttribution(base_model, preprocess, device)
        attr_base = chefer_base.attribute(image, text_query, tokenizer)
        
        # Fine-tuned (swap backbone)
        original_visual = base_model.visual
        base_model.visual = classifier.visual 
        chefer_ft = CheferAttribution(base_model, preprocess, device)
        attr_ft = chefer_ft.attribute(image, text_query, tokenizer)
        base_model.visual = original_visual  # Restore
        
        plot_side_by_side(image, attr_base, attr_ft, label, idx, method_name="Chefer")

    ###########
    # Attention Rollout (class-agnostic)
    ###########
    print(f"  - Running Attention Rollout for sample {idx}...")
    
    # Base model
    rollout_base = AttentionRollout(base_model, preprocess, device, head_fusion="mean", discard_ratio=0.9)
    attr_base = rollout_base.attribute(image)
    
    # Fine-tuned (swap backbone)
    original_visual = base_model.visual
    base_model.visual = classifier.visual
    rollout_ft = AttentionRollout(base_model, preprocess, device, head_fusion="mean", discard_ratio=0.9)
    attr_ft = rollout_ft.attribute(image)
    base_model.visual = original_visual  # Restore
    
    plot_side_by_side(image, attr_base, attr_ft, label, idx, method_name="AttentionRollout")

    ###########
    # Gradient Rollout (class-specific)
    ###########
    print(f"  - Running Gradient Rollout for sample {idx}...")
    text_query = f"a photo of a {label.lower()}"
    
    for param in base_model.visual.parameters():
        param.requires_grad = True
    for param in classifier.visual.parameters():
        param.requires_grad = True
    
    # Base model
    grad_rollout_base = GradientRollout(base_model, preprocess, device, discard_ratio=0.9)
    attr_base = grad_rollout_base.attribute(image, text_query=text_query, tokenizer=tokenizer)
    
    # Fine-tuned (swap backbone)
    original_visual = base_model.visual
    base_model.visual = classifier.visual
    grad_rollout_ft = GradientRollout(base_model, preprocess, device, discard_ratio=0.9)
    attr_ft = grad_rollout_ft.attribute(image, text_query=text_query, tokenizer=tokenizer)
    base_model.visual = original_visual  # Restore
    
    plot_side_by_side(image, attr_base, attr_ft, label, idx, method_name="GradientRollout")

