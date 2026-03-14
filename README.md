# BiomedCLIP XAI Project

This repository provides tools for finetuning BiomedCLIP on medical imaging datasets and explaining its predictions using multiple explainability methods.

## Project Structure

```
biomedclip-xai/
├── biomed_src/
│   ├── dataset.py           # Data loading, splitting, and mapping logic
│   ├── model.py             # BiomedCLIP classification head & Lightning module
│   ├── train_utils.py       # Lightning DataModule and training utilities
│   ├── fixlip_wrapper.py    # OpenClipGame wrapper for FIxLIP compatibility
│   └── xai/                  # Explainability methods
│       ├── base.py           # Abstract base class for XAI methods
│       ├── integrated_gradients.py
│       ├── chefer.py
│       ├── fixlip_explainer.py
│       ├── attention_rollout.py
│       ├── gradient_rollout.py
│       └── eval/             # Evaluation metrics
│           ├── __init__.py
│           └── metrics.py    # Insertion/Deletion AUC, AID score
├── train.py                 # Script for finetuning BiomedCLIP
├── notebooks/
│   ├── finetuned_explanation.py  # Visual explanations (Base vs Fine-tuned)
│   └── eval_explanations.py      # Quantitative evaluation of XAI methods
└── third_party/
    └── fixlip/              # FIxLIP core library submodule
```

## Usage

### 1. Install Dependencies
```bash
conda env create -f env.yml
conda activate biomed_xai
```

### 2. Finetuning
To finetune BiomedCLIP on the brain tumor dataset:
```bash
python train.py --epochs 20
```

### 3. Visual Explanations
Generate side-by-side heatmaps comparing base vs fine-tuned model:
```bash
python notebooks/finetuned_explanation.py
```

This generates confusion matrix and visual explanations (heatmaps) for all XAI methods.

### 4. Quantitative Evaluation
Evaluate XAI methods using insertion/deletion metrics:
```bash
python notebooks/eval_explanations.py --num_samples 50 --n_steps 50
```

**Options:**
| Flag | Default | Description |
|------|---------|-------------|
| `--num_samples` | 10 | Number of validation samples to evaluate |
| `--n_steps` | 50 | Steps per insertion/deletion curve |
| `--fixlip_budget` | 32768 | FIxLIP sampling budget (2^15) |
| `--methods` | all 5 | Space-separated list of methods |
| `--seed` | 42 | Random seed |

**Results saved to:** `notebooks/Results/xai_evaluation_results.csv`

---

## XAI Methods

All methods inherit from `BASExAI` and implement the same interface:
```python
def attribute(image, target_class_idx, **kwargs) -> np.ndarray  # Returns 2D heatmap
```

### 1. Integrated Gradients (IG)



### 2. Chefer Attribution



### 3. Attention Rollout

**Type:** Attention-based, Class-agnostic

Propagates attention through all transformer layers by multiplying attention matrices, accounting for residual connections.

**How it works:**
1. For each layer: fuse attention heads (mean/max/min)
2. Add identity for residual: A' = (A + I) / 2
3. Normalize and multiply: R = A' × R
4. Extract CLS->patches attention from final R

**Key property:** Does not use gradients, so it's class-agnostic (same for all classes).

**Output:** Patch-level attention map (grid_size × grid_size, e.g., 14×14 for ViT-B/16)

### 4. Gradient Rollout

**Type:** Attention + Gradient, Class-specific

Extends attention rollout by weighting each attention layer with its gradient with respect to the target class.

**How it works:**
1. Forward pass to collect attention matrices
2. Backward pass to collect attention gradients
3. Weight attention by gradient: (A × grad).clamp(min=0)
4. Apply rollout multiplication through layers

**Key property:** Gradient weighting makes it class-specific (different visualization for different target classes).

**Output:** Patch-level attribution map (grid_size × grid_size)

### 5. FIxLIP (Feature Interaction via Shapley)

**Type:** Game-theoretic, Cross-modal

Computes Shapley/Banzhaf interaction values for image-text pairs. Treats image patches and text tokens as "players" and measures their contribution to the similarity score.

**How it works:**
1. Create coalitions of players (patches + tokens)
2. Evaluate model on masked inputs
3. Solve weighted least squares to get interaction values
4. Extract image patch attributions

**Unique feature:** Explains both image AND text contributions, plus their interactions.

**Output:** 14×14 patch-level attribution + full interaction values (optional)

---

## Method Comparison

| Method | Class-specific? | Uses Gradients? | Cross-modal? |
|--------|-----------------|-----------------|--------------|
| Integrated Gradients | ✅ Yes | ✅ Yes | ❌ No |
| Chefer | ✅ Yes | ✅ Yes | ❌ No |
| Attention Rollout | ❌ No | ❌ No | ❌ No |
| Gradient Rollout | ✅ Yes | ✅ Yes | ❌ No |
| FIxLIP | ✅ Yes (via text) | ❌ No | ✅ Yes |

---

## Evaluation Metrics

The evaluation framework measures **faithfulness** of explanations using insertion/deletion tests (based on [FIxLIP](https://arxiv.org/abs/2508.05430)).

### How It Works

1. **Rank patches** by attribution value (most important → least important)
2. **Progressively mask** patches and measure classifier confidence
3. **Compute area** under the resulting curves

```
P(correct class)
    ↑
1.0 |●───────────────○ LIF (remove least important first)
    |  \
    |   \
0.5 |    \
    |     \───────────● MIF (remove most important first)
0.0 |_____________________→
    0%   Patches removed   100%
```

### Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Insertion AUC** | Area under MIF insertion curve | Higher = better (important patches quickly increase score) |
| **Deletion AUC** | Area under MIF deletion curve | Lower = better (removing important patches quickly drops score) |
| **AID** | mean(LIF - MIF) | Higher = better (larger gap = more faithful explanation) |

### Notes for FIxLIP Evaluation

FIxLIP values can be **positive** (increases similarity) or **negative** (decreases similarity). For evaluation, we use `use_absolute=True` to sort by `|value|` since both high positive and high negative values indicate importance.

---

## Configuration Notes

- **Reproducibility:** Ensure the `random_state` in the script matches the `--seed` used during training (default is `42`). This guarantees the validation split is identical.
- **Paths:** Update `DIR_INDEX` to point to your checkpoint folder.
- **Checkpoint:** The script loads `checkpoints/{DIR_INDEX}/best.ckpt` (best validation accuracy).

## Output Files

### From `finetuned_explanation.py` (Visual)
Located in `notebooks/Plots/`:
- `ConfusionMatrix.png` - Validation confusion matrix
- `Loss.png` - Training curves (if metrics.csv exists)
- `{Method}_Comparison_{idx}.png` - Side-by-side heatmap (Base vs Fine-tuned)
- `FIxLIP_IV_SideBySide_{idx}.png` - Detailed FIxLIP interaction visualization

### From `eval_explanations.py` (Quantitative)
Located in `notebooks/Results/`:
- `xai_evaluation_results.csv` - Per-sample metrics for all methods
- `xai_evaluation_results_summary.csv` - Aggregated statistics (mean ± std)
