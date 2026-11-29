"""
Stage 6B: Open Pool (238k+ Passages) + Typographic Stylometry + LinearSVC / SGDLogReg.
Evaluated strictly on the official 5-fold StratifiedGroupKFold (prompt_id, random_state=42).
Zero leakage: TF-IDF & MinMaxScaler fit inside each fold; Open Pool added only to train folds.
"""

from pathlib import Path
import gc
import time
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier

from src.validate import (
    get_cv_splitter,
    verify_zero_leakage,
    evaluate_predictions,
)
from src.stylometric_features import StylometricFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def lofo_blend(probs_a: np.ndarray, probs_b: np.ndarray, y_true: np.ndarray, splits: list, classes: list) -> tuple:
    """Leave-One-Fold-Out weight selection for blending two OOF probability matrices."""
    oof_blend = np.zeros_like(probs_a)
    selected_weights = []
    weights_grid = np.linspace(0.0, 1.0, 21)

    for tr_idx, va_idx in splits:
        best_w = 0.5
        best_score = -1.0
        y_tr = y_true[tr_idx]
        for w in weights_grid:
            p_tr = w * probs_a[tr_idx] + (1.0 - w) * probs_b[tr_idx]
            preds_tr = np.array(classes)[np.argmax(p_tr, axis=1)]
            score = evaluate_predictions(y_tr, preds_tr, classes)["balanced_accuracy"]
            if score > best_score:
                best_score = score
                best_w = float(w)
        selected_weights.append(best_w)
        oof_blend[va_idx] = best_w * probs_a[va_idx] + (1.0 - best_w) * probs_b[va_idx]

    return oof_blend, selected_weights


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Load Official Train & Open Pool
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    op_df = pd.read_parquet(DATA_DIR / "open_pool" / "ntl_open_pool.parquet", columns=["text", "model"])

    classes = sorted(train_df["model"].unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}

    y_official = train_df["model"].map(label2id).values
    y_op = op_df["model"].map(label2id).values

    official_texts = train_df["text"].astype(str).tolist()
    op_texts = op_df["text"].astype(str).tolist()

    print(f"Official train: {len(official_texts)} rows | Open Pool: {len(op_texts)} rows | Classes: {len(classes)}")

    # 2. Grouped CV Splits on Official Train ONLY
    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)
    print("Verification Passed: 0 prompt leakage across all 5 official folds.")

    # 3. Extract 69 Typographic + Stylometric features (instance-level, zero leakage)
    print("Extracting 69 stylometric + typographic features for Official + Open Pool...")
    t_feat = time.perf_counter()
    extractor = StylometricFeatureExtractor(include_typographic_invariants=True)
    style_official = extractor.fit_transform(official_texts).astype(np.float32)
    style_op = extractor.transform(op_texts).astype(np.float32)
    print(f"Feature extraction finished in {time.perf_counter() - t_feat:.1f}s.")

    del op_df
    gc.collect()

    n_off = len(official_texts)
    n_cls = len(classes)
    oof_svc_scores = np.zeros((n_off, n_cls), dtype=np.float64)
    oof_sgd_probs = np.zeros((n_off, n_cls), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        f_start = time.perf_counter()
        print(f"\n--- Fold {fold_idx + 1}/5 ---")

        tr_texts = [official_texts[i] for i in tr_idx] + op_texts
        va_texts = [official_texts[i] for i in va_idx]
        y_tr = np.concatenate([y_official[tr_idx], y_op])

        # Fold-safe Word & Char TF-IDF (float32 for low RAM footprint)
        word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=60000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 5),
            min_df=5,
            max_features=80000,
            sublinear_tf=True,
            dtype=np.float32,
        )

        X_tr_w = word_vec.fit_transform(tr_texts)
        X_va_w = word_vec.transform(va_texts)

        X_tr_c = char_vec.fit_transform(tr_texts)
        X_va_c = char_vec.transform(va_texts)

        # Fold-safe MinMaxScaler on stylometry
        scaler = MinMaxScaler()
        S_tr_raw = np.vstack([style_official[tr_idx], style_op])
        S_tr = csr_matrix(scaler.fit_transform(S_tr_raw).astype(np.float32))
        S_va = csr_matrix(scaler.transform(style_official[va_idx]).astype(np.float32))

        X_tr = hstack([X_tr_w, X_tr_c, S_tr]).tocsr()
        X_va = hstack([X_va_w, X_va_c, S_va]).tocsr()

        del X_tr_w, X_tr_c, S_tr_raw, S_tr, X_va_w, X_va_c, S_va, tr_texts
        gc.collect()

        # E19-A: LinearSVC with balanced class weights
        t_svc = time.perf_counter()
        svc = LinearSVC(C=0.3, class_weight="balanced", dual="auto", random_state=42, max_iter=2000)
        svc.fit(X_tr, y_tr)
        dec_va = svc.decision_function(X_va)
        oof_svc_scores[va_idx] = dec_va
        svc_preds = np.array(classes)[np.argmax(dec_va, axis=1)]
        svc_bal = evaluate_predictions(train_df["model"].values[va_idx], svc_preds, classes)["balanced_accuracy"]
        print(f"E19-A LinearSVC ({time.perf_counter() - t_svc:.1f}s) | Fold {fold_idx + 1} BalAcc: {svc_bal:.4f}")

        # E19-B: SGDClassifier LogLoss with balanced class weights
        t_sgd = time.perf_counter()
        sgd = SGDClassifier(
            loss="log_loss",
            alpha=5e-6,
            class_weight="balanced",
            max_iter=25,
            tol=1e-3,
            random_state=42,
        )
        sgd.fit(X_tr, y_tr)
        probs_va = sgd.predict_proba(X_va)
        oof_sgd_probs[va_idx] = probs_va
        sgd_preds = np.array(classes)[np.argmax(probs_va, axis=1)]
        sgd_bal = evaluate_predictions(train_df["model"].values[va_idx], sgd_preds, classes)["balanced_accuracy"]
        print(f"E19-B SGDLogReg ({time.perf_counter() - t_sgd:.1f}s) | Fold {fold_idx + 1} BalAcc: {sgd_bal:.4f}")

        del X_tr, X_va, svc, sgd
        gc.collect()
        print(f"Fold {fold_idx + 1} finished in {time.perf_counter() - f_start:.1f}s")

    # 4. Evaluate Overall OOF
    y_true_str = train_df["model"].values
    oof_svc_probs = softmax(oof_svc_scores, axis=1)
    oof_blend, blend_weights = lofo_blend(oof_svc_probs, oof_sgd_probs, y_true_str, splits, classes)

    summary = {}
    for name, probs in [
        ("E19-A_OpenPool_Typo_LinearSVC", oof_svc_probs),
        ("E19-B_OpenPool_Typo_SGDLogReg", oof_sgd_probs),
        ("E19-Ens_OpenPool_SVC_SGD_LOFO", oof_blend),
    ]:
        preds = np.array(classes)[np.argmax(probs, axis=1)]
        m = evaluate_predictions(y_true_str, preds, classes)
        summary[name] = {
            "balanced_accuracy": round(m["balanced_accuracy"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "accuracy": round(m["accuracy"], 5),
            "classification_report": m["classification_report"],
        }
        print(f"\n{name:35s} | OOF BalAcc: {m['balanced_accuracy']:.4f} | MacroF1: {m['macro_f1']:.4f}")

    # Save OOF predictions & JSON report
    oof_df = train_df[["id", "prompt_id", "model"]].copy()
    oof_df["pred_e19a_svc"] = np.array(classes)[np.argmax(oof_svc_probs, axis=1)]
    oof_df["pred_e19b_sgd"] = np.array(classes)[np.argmax(oof_sgd_probs, axis=1)]
    oof_df["pred_e19_ens"] = np.array(classes)[np.argmax(oof_blend, axis=1)]
    for idx, c in enumerate(classes):
        oof_df[f"prob_{c}"] = oof_blend[:, idx]
    oof_df.to_csv(OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv", index=False)

    payload = {
        "open_pool_rows": len(op_texts),
        "official_rows": len(official_texts),
        "lofo_blend_weights": blend_weights,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "experiments": {
            k: {
                "balanced_accuracy": v["balanced_accuracy"],
                "macro_f1": v["macro_f1"],
                "accuracy": v["accuracy"],
            }
            for k, v in summary.items()
        },
        "best_classification_report": summary["E19-Ens_OpenPool_SVC_SGD_LOFO"]["classification_report"],
    }
    with open(REPORTS_DIR / "stage6_open_pool_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nStage 6B Open Pool complete in {payload['runtime_sec']}s!")


if __name__ == "__main__":
    main()
