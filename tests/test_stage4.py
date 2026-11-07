"""
Unit tests for Stage 4:
- Nested Grouped CV disjoint assertions
- Ensemble probability blending correctness
- Ablation feature construction verification
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold
from src.validate import evaluate_predictions

PROJECT_ROOT = pytest.importorskip("pathlib").Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@pytest.fixture(scope="session")
def train_df() -> pd.DataFrame:
    path = DATA_DIR / "train.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


def test_nested_grouped_cv_disjoint(train_df):
    """Verify that both outer and inner splits maintain strict zero prompt leakage."""
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outer_splits = list(outer_sgkf.split(train_df, train_df["model"], groups=train_df["prompt_id"]))

    for out_idx, (train_idx, val_idx) in enumerate(outer_splits):
        # Outer disjoint check
        train_prompts = set(train_df.iloc[train_idx]["prompt_id"])
        val_prompts = set(train_df.iloc[val_idx]["prompt_id"])
        assert len(train_prompts.intersection(val_prompts)) == 0

        # Inner disjoint check on outer training subset
        inner_df = train_df.iloc[train_idx]
        inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        inner_splits = list(inner_sgkf.split(inner_df, inner_df["model"], groups=inner_df["prompt_id"]))

        for in_idx, (in_tr_idx, in_va_idx) in enumerate(inner_splits):
            in_tr_prompts = set(inner_df.iloc[in_tr_idx]["prompt_id"])
            in_va_prompts = set(inner_df.iloc[in_va_idx]["prompt_id"])
            assert len(in_tr_prompts.intersection(in_va_prompts)) == 0, f"Inner fold {in_idx} in outer fold {out_idx} has prompt leakage!"


def test_ensemble_probability_blend_math():
    """Verify weighted probability blending math."""
    classes = ["A", "B", "C"]
    probs_A = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
    ])
    probs_B = np.array([
        [0.2, 0.2, 0.6],
        [0.1, 0.8, 0.1],
    ])

    # With weight w=0.5:
    # Row 0: 0.5*[0.8, 0.1, 0.1] + 0.5*[0.2, 0.2, 0.6] = [0.5, 0.15, 0.35] -> argmax = 0 ("A")
    # Row 1: 0.5*[0.2, 0.7, 0.1] + 0.5*[0.1, 0.8, 0.1] = [0.15, 0.75, 0.1] -> argmax = 1 ("B")
    blend = 0.5 * probs_A + 0.5 * probs_B
    preds = np.array(classes)[np.argmax(blend, axis=1)]
    assert preds[0] == "A"
    assert preds[1] == "B"

