"""
Training and Experimentation Pipeline for Name That LLM.
Executes 5-fold StratifiedGroupKFold CV across 4 baseline architectures:
- E01: Word-level TF-IDF + LinearSVC
- E02: Character-level TF-IDF + LinearSVC
- E03: Combined Word & Char TF-IDF + LinearSVC
- E04: Combined TF-IDF + Logistic Regression
Generates OOF predictions, evaluation metrics, and test submissions.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from src.features import get_word_vectorizer, get_char_vectorizer, get_combined_vectorizer
from src.validate import (
    get_cv_splitter,
    verify_zero_leakage,
    evaluate_predictions,
    plot_confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def get_pipeline(exp_id: str) -> Pipeline:
    """Instantiate the pipeline for the given experiment ID."""
    if exp_id == "E01":
        # Word-level TF-IDF + LinearSVC
        return Pipeline([
            ("tfidf", get_word_vectorizer(ngram_range=(1, 2), max_features=15000)),
            ("clf", LinearSVC(C=1.0, dual="auto", random_state=42, max_iter=3000)),
        ])
    elif exp_id == "E02":
        # Char-level TF-IDF + LinearSVC
        return Pipeline([
            ("tfidf", get_char_vectorizer(ngram_range=(3, 5), max_features=25000)),
            ("clf", LinearSVC(C=1.0, dual="auto", random_state=42, max_iter=3000)),
        ])
    elif exp_id == "E03":
        # Combined Word + Char TF-IDF + LinearSVC
        return Pipeline([
            ("tfidf", get_combined_vectorizer(
                word_ngram_range=(1, 2), word_max_features=15000,
                char_ngram_range=(3, 5), char_max_features=25000,
            )),
            ("clf", LinearSVC(C=1.0, dual="auto", random_state=42, max_iter=3000)),
        ])
    elif exp_id == "E04":
        # Combined Word + Char TF-IDF + Logistic Regression
        return Pipeline([
            ("tfidf", get_combined_vectorizer(
                word_ngram_range=(1, 2), word_max_features=15000,
                char_ngram_range=(3, 5), char_max_features=25000,
            )),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
        ])
    else:
        raise ValueError(f"Unknown experiment ID: {exp_id}")


def run_experiment(exp_id: str, exp_desc: str, df: pd.DataFrame, splits: list[tuple[np.ndarray, np.ndarray]], classes: list[str]) -> tuple[dict, np.ndarray, list]:
    print(f"\n{'='*70}")
    print(f"Running Experiment {exp_id}: {exp_desc}")
    print(f"{'='*70}")

    oof_preds = np.empty(len(df), dtype=object)
    fold_metrics = []
    trained_models = []

    X = df["text"].values
    y = df["model"].values

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        pipeline = get_pipeline(exp_id)
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        pipeline.fit(X_train, y_train)
        val_pred = pipeline.predict(X_val)
        oof_preds[val_idx] = val_pred
        trained_models.append(pipeline)

        fold_eval = evaluate_predictions(y_val, val_pred, classes)
        fold_metrics.append({
            "fold": fold_idx + 1,
            "balanced_accuracy": fold_eval["balanced_accuracy"],
            "accuracy": fold_eval["accuracy"],
            "macro_f1": fold_eval["macro_f1"],
        })
        print(f"Fold {fold_idx + 1}: Balanced Acc = {fold_eval['balanced_accuracy']:.4f} | Acc = {fold_eval['accuracy']:.4f} | Macro F1 = {fold_eval['macro_f1']:.4f}")

    overall_eval = evaluate_predictions(y, oof_preds, classes)
    bal_accs = [fm["balanced_accuracy"] for fm in fold_metrics]
    
    result = {
        "exp_id": exp_id,
        "description": exp_desc,
        "overall_balanced_accuracy": overall_eval["balanced_accuracy"],
        "overall_accuracy": overall_eval["accuracy"],
        "overall_macro_f1": overall_eval["macro_f1"],
        "mean_fold_balanced_accuracy": round(float(np.mean(bal_accs)), 5),
        "std_fold_balanced_accuracy": round(float(np.std(bal_accs)), 5),
        "fold_metrics": fold_metrics,
        "classification_report": overall_eval["classification_report"],
    }
    
    print(f"--- {exp_id} Summary ---")
    print(f"Mean Fold Balanced Accuracy: {result['mean_fold_balanced_accuracy']:.4f} ± {result['std_fold_balanced_accuracy']:.4f}")
    print(f"Overall OOF Balanced Accuracy: {result['overall_balanced_accuracy']:.4f}")
    print(f"Overall OOF Macro F1: {result['overall_macro_f1']:.4f}")

    return result, oof_preds, trained_models


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    classes = sorted(train_df["model"].unique().tolist())

    # Build StratifiedGroupKFold splits
    sgkf = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    
    # Strictly verify zero group leakage
    verify_zero_leakage(train_df, "prompt_id", splits)
    print("Verification Passed: 0 group overlap between training and validation folds across all 5 folds.")

    experiments = [
        ("E01", "Word-level TF-IDF (1-2) + LinearSVC"),
        ("E02", "Char-level TF-IDF (3-5) + LinearSVC"),
        ("E03", "Combined Word (1-2) & Char (3-5) TF-IDF + LinearSVC"),
        ("E04", "Combined Word (1-2) & Char (3-5) TF-IDF + Logistic Regression"),
    ]

    all_results = {}
    oof_predictions_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
    })
    
    best_exp_id = None
    best_bal_acc = -1.0
    best_models = None
    best_preds = None

    for exp_id, desc in experiments:
        res, oof_preds, trained_models = run_experiment(exp_id, desc, train_df, splits, classes)
        all_results[exp_id] = res
        oof_predictions_df[f"pred_{exp_id}"] = oof_preds

        if res["overall_balanced_accuracy"] > best_bal_acc:
            best_bal_acc = res["overall_balanced_accuracy"]
            best_exp_id = exp_id
            best_models = trained_models
            best_preds = oof_preds

    # Save OOF Predictions
    oof_predictions_df["pred_best_model"] = best_preds
    oof_csv_path = OUTPUTS_DIR / "oof_predictions.csv"
    oof_predictions_df.to_csv(oof_csv_path, index=False)
    print(f"\nSaved OOF predictions to {oof_csv_path}")

    # Plot Confusion Matrix for Best Model
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(train_df["model"].values, best_preds, classes, cm_path)
    print(f"Saved best model ({best_exp_id}) confusion matrix to {cm_path}")

    # Generate test predictions using ensemble of 5 folds of best model
    print(f"\nGenerating test set predictions using 5-fold ensemble of {best_exp_id}...")
    X_test = test_df["text"].values
    test_fold_preds = []
    for model in best_models:
        test_fold_preds.append(model.predict(X_test))

    # Majority vote across folds (or first fold if unanimous)
    test_preds_final = []
    for i in range(len(test_df)):
        sample_preds = [preds[i] for preds in test_fold_preds]
        # Most common prediction
        final_p = max(set(sample_preds), key=sample_preds.count)
        test_preds_final.append(final_p)

    submission_df = pd.DataFrame({
        "id": test_df["id"],
        "model": test_preds_final,
    })
    submission_parquet_path = OUTPUTS_DIR / "test_submission.parquet"
    submission_df.to_parquet(submission_parquet_path, index=False)
    print(f"Saved test predictions to {submission_parquet_path}")

    # Save all experimental metrics to reports/baseline_results.json
    results_summary = {
        "best_experiment": best_exp_id,
        "best_balanced_accuracy": best_bal_acc,
        "experiments": all_results,
    }
    results_json_path = REPORTS_DIR / "baseline_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Saved baseline results summary to {results_json_path}")


if __name__ == "__main__":
    main()

