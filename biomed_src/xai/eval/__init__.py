"""
XAI Evaluation Metrics

Provides insertion/deletion metrics and AID score computation
based on the FIxLIP evaluation framework.
"""

from .metrics import (
    compute_insertion_deletion_curves,
    compute_insertion_auc,
    compute_deletion_auc,
    compute_aid,
    evaluate_explanation,
)

__all__ = [
    "compute_insertion_deletion_curves",
    "compute_insertion_auc", 
    "compute_deletion_auc",
    "compute_aid",
    "evaluate_explanation",
]
