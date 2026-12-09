"""Evaluation metrics — macro-F1 headline, accuracy secondary. Always.

WM-811K is ~85% "None" (PROPOSAL.md): accuracy alone would crown a model
that finds nothing. Every evaluation in this project goes through
:func:`evaluate`, which always returns macro-F1, per-class recall /
precision / F1, the confusion matrix, AND accuracy — accuracy is never
reported on its own anywhere.

Implemented in plain numpy (no sklearn dependency) so the numbers are
hand-checkable — see tests/test_metrics.py.
"""

from __future__ import annotations

import numpy as np

from .data_loading import CLASS_NAMES


def confusion_matrix_data(y_true, y_pred, n_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    """Confusion matrix, rows = true class, cols = predicted class."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def evaluate(y_true, y_pred, class_names=CLASS_NAMES) -> dict:
    """Full evaluation dict. Macro-F1 first — key order is deliberate."""
    n = len(class_names)
    cm = confusion_matrix_data(y_true, y_pred, n)
    per_class_recall, per_class_precision, per_class_f1 = {}, {}, {}
    f1s = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        per_class_recall[name] = round(float(recall), 4)
        per_class_precision[name] = round(float(precision), 4)
        per_class_f1[name] = round(float(f1), 4)
        f1s.append(f1)
    total = int(cm.sum())
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class_recall": per_class_recall,
        "per_class_precision": per_class_precision,
        "per_class_f1": per_class_f1,
        "accuracy": round(float(np.trace(cm) / total), 4) if total else 0.0,
        "confusion_matrix": cm.tolist(),
        "n_test": total,
    }


def always_none_predictions(y_true, none_index: int = None) -> np.ndarray:
    """The floor baseline: predict 'None' for every wafer."""
    if none_index is None:
        none_index = CLASS_NAMES.index("None")
    return np.full(len(y_true), none_index, dtype=np.int64)


def evaluate_always_none(y_true, class_names=CLASS_NAMES) -> dict:
    """Score the always-None baseline through the same evaluate() path."""
    return evaluate(y_true, always_none_predictions(y_true), class_names)
