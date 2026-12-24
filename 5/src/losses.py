"""Losses and metrics shared by all experiments."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from src.data import ID2LABEL


def build_class_weights(labels, num_classes=3):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(w, dtype=torch.float32)


def classification_loss(logits, targets, loss_type="ce", class_weights=None,
                        label_smoothing=0.0):
    """loss_type: ce | wce | focal | wce_ls (weighted CE + label smoothing)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(1, targets.unsqueeze(1)).squeeze(1)
    smoothed = -logp.mean(dim=-1)
    if loss_type == "focal":
        p = logp.exp().gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = ((1.0 - p) ** 2.0) * nll
    else:
        loss = nll
    if label_smoothing > 0:
        loss = (1.0 - label_smoothing) * loss + label_smoothing * smoothed
    if loss_type in {"wce", "wce_ls"} and class_weights is not None:
        loss = loss * class_weights[targets]
    return loss.mean()


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2],
        target_names=[ID2LABEL[i] for i in range(3)], output_dict=True, zero_division=0,
    )
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score")}
            for name in ("negative", "neutral", "positive")
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }
