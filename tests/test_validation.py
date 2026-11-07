"""
Automated test suite verifying validation protocol integrity for Name That LLM:
- Strict zero prompt leakage across folds
- Handling of all 18 target classes
- Reproducibility across runs
- Correct metric calculations
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.validate import (
    get_cv_splitter,
    verify_zero_leakage,
    evaluate_predictions,
)
from src.features import get_word_vectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@pytest.fixture(scope="session")
def train_df() -> pd.DataFrame:
    path = DATA_DIR / "train.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


def test_no_prompt_leakage(train_df):
    """Verify that train and validation folds share 0 prompts across all 5 folds."""
    sgkf = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    
    assert len(splits) == 5, f"Expected 5 splits, got {len(splits)}"
    
    # Assert verify_zero_leakage does not raise ValueError
    assert verify_zero_leakage(train_df, "prompt_id", splits) is True

    # Explicit set check
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_prompts = set(train_df.iloc[train_idx]["prompt_id"])
        val_prompts = set(train_df.iloc[val_idx]["prompt_id"])
        overlap = train_prompts.intersection(val_prompts)
        assert len(overlap) == 0, f"Fold {fold_idx} had overlapping prompt_ids: {overlap}"


def test_all_classes_handled(train_df):
    """Verify all 18 classes exist and are covered across validation splits."""
    classes = train_df["model"].unique().tolist()
    assert len(classes) == 18, f"Expected 18 classes, found {len(classes)}"

    sgkf = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["model"], groups=train_df["prompt_id"]))

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_classes = set(train_df.iloc[train_idx]["model"])
        val_classes = set(train_df.iloc[val_idx]["model"])
        # All classes must be present in training fold
        assert len(train_classes) == 18, f"Fold {fold_idx} train fold missing classes: {set(classes) - train_classes}"
        # All classes must be present in validation fold
        assert len(val_classes) == 18, f"Fold {fold_idx} val fold missing classes: {set(classes) - val_classes}"


def test_reproducibility(train_df):
    """Verify identical predictions are produced with identical seeds on fold 0."""
    sgkf = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(sgkf.split(train_df, train_df["model"], groups=train_df["prompt_id"]))

    X_train, y_train = train_df.iloc[train_idx]["text"].values, train_df.iloc[train_idx]["model"].values
    X_val = train_df.iloc[val_idx]["text"].values

    def run_sub():
        pipe = Pipeline([
            ("tfidf", get_word_vectorizer(ngram_range=(1, 1), max_features=1000)),
            ("clf", LinearSVC(C=1.0, dual="auto", random_state=42, max_iter=1000)),
        ])
        pipe.fit(X_train, y_train)
        return pipe.predict(X_val)

    preds_1 = run_sub()
    preds_2 = run_sub()
    np.testing.assert_array_equal(preds_1, preds_2, err_msg="Model predictions were not deterministic!")


def test_metric_calculation():
    """Verify correct calculation of balanced accuracy, accuracy, and macro F1 against synthetic ground truth."""
    classes = ["A", "B"]
    y_true = np.array(["A", "A", "B", "B"])
    y_pred = np.array(["A", "B", "B", "B"])
    # Class A: recall = 1/2 = 0.5, Class B: recall = 2/2 = 1.0 -> Balanced Acc = (0.5 + 1.0) / 2 = 0.75
    # Overall Accuracy: 3/4 = 0.75
    # Class A: P = 1/1 = 1.0, R = 1/2 = 0.5, F1 = 2*(1*0.5)/(1.5) = 2/3 = 0.66667
    # Class B: P = 2/3 = 0.66667, R = 2/2 = 1.0, F1 = 2*(2/3 * 1)/(5/3) = 4/5 = 0.8
    # Macro F1 = (2/3 + 4/5) / 2 = (10/15 + 12/15) / 2 = 22/30 = 0.73333

    results = evaluate_predictions(y_true, y_pred, classes)
    assert abs(results["balanced_accuracy"] - 0.75) < 1e-4
    assert abs(results["accuracy"] - 0.75) < 1e-4
    assert abs(results["macro_f1"] - 0.73333) < 1e-4

