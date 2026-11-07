"""
Validation module for Name That LLM.
Implements leak-free StratifiedGroupKFold cross-validation,
rigorous group-disjoint verification, metrics calculation, and evaluation reporting.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def get_cv_splitter(n_splits: int = 5, shuffle: bool = True, random_state: int = 42) -> StratifiedGroupKFold:
    """Return configured StratifiedGroupKFold cross-validator."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)


def verify_zero_leakage(df: pd.DataFrame, group_col: str, splits: list[tuple[np.ndarray, np.ndarray]]) -> bool:
    """Verify strictly zero group overlap between train and validation folds."""
    groups = df[group_col].values
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        overlap = train_groups.intersection(val_groups)
        if len(overlap) > 0:
            raise ValueError(f"Fold {fold_idx} has group leakage! Overlapping groups: {overlap}")
    return True


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    """Compute balanced accuracy, accuracy, macro F1, and per-class classification report."""
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cls_report = classification_report(y_true, y_pred, labels=classes, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    return {
        "balanced_accuracy": round(bal_acc, 5),
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "classification_report": cls_report,
        "confusion_matrix": cm,
        "classes": classes,
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], output_path: Path):
    """Plot and save a normalized confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar_kws={"label": "Normalized Recall"},
    )
    plt.title("Out-of-Fold Normalized Confusion Matrix", fontsize=14, weight="bold")
    plt.xlabel("Predicted Model Class", fontsize=12)
    plt.ylabel("True Model Class", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

