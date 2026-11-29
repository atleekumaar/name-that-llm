"""
Stage 6: Forensic Typographic Invariants + Dual-SVC Experiments (CPU-only, Zero Leakage).
Evaluates on identical 5-fold StratifiedGroupKFold (prompt_id, random_state=42).
Preserves all Stage 1-5 artifacts.
"""

from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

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


def run_fold_models(train_df: pd.DataFrame, splits: list, classes: list) -> dict:
    """Run E18-A (Typographic LogReg) and E18-B (Dual-SVC) across 5 grouped folds."""
    n_samples = len(train_df)
    n_classes = len(classes)
    label2id = {c: i for i, c in enumerate(classes)}
    y_all = train_df["model"].map(label2id).values
    texts = train_df["text"].astype(str).tolist()

    print("Extracting 69 stylometric + typographic invariant features...")
    t0 = time.perf_counter()
    extractor = StylometricFeatureExtractor(include_typographic_invariants=True)
    raw_style = extractor.fit_transform(texts)
    print(f"Extracted {raw_style.shape[1]} features in {time.perf_counter() - t0:.2f}s.")

    oof_e18a = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_svc_word = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_svc_char_style = np.zeros((n_samples, n_classes), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        f_start = time.perf_counter()
        tr_texts = [texts[i] for i in tr_idx]
        va_texts = [texts[i] for i in va_idx]
        y_tr = y_all[tr_idx]

        # Fold-safe TF-IDF vectorizers
        word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=30000,
            sublinear_tf=True,
        )
        char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 5),
            min_df=3,
            max_features=45000,
            sublinear_tf=True,
        )

        X_tr_word = word_vec.fit_transform(tr_texts)
        X_va_word = word_vec.transform(va_texts)

        X_tr_char = char_vec.fit_transform(tr_texts)
        X_va_char = char_vec.transform(va_texts)

        # Fold-safe stylometry scaling
        scaler = MinMaxScaler()
        S_tr = csr_matrix(scaler.fit_transform(raw_style[tr_idx]))
        S_va = csr_matrix(scaler.transform(raw_style[va_idx]))

        # E18-A: Combined Word + Char + Typographic Stylometry -> LogisticRegression
        X_tr_all = hstack([X_tr_word, X_tr_char, S_tr]).tocsr()
        X_va_all = hstack([X_va_word, X_va_char, S_va]).tocsr()

        clf_lr = LogisticRegression(C=2.0, max_iter=2000, random_state=42)
        clf_lr.fit(X_tr_all, y_tr)
        oof_e18a[va_idx] = clf_lr.predict_proba(X_va_all)

        # E18-B View 1: Word TF-IDF -> Calibrated LinearSVC
        svc_word = CalibratedClassifierCV(
            LinearSVC(C=0.5, dual="auto", random_state=42, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        svc_word.fit(X_tr_word, y_tr)
        oof_svc_word[va_idx] = svc_word.predict_proba(X_va_word)

        # E18-B View 2: Char TF-IDF + Typographic Stylometry -> Calibrated LinearSVC
        X_tr_cs = hstack([X_tr_char, S_tr]).tocsr()
        X_va_cs = hstack([X_va_char, S_va]).tocsr()
        svc_cs = CalibratedClassifierCV(
            LinearSVC(C=0.5, dual="auto", random_state=42, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        svc_cs.fit(X_tr_cs, y_tr)
        oof_svc_char_style[va_idx] = svc_cs.predict_proba(X_va_cs)

        print(f"Fold {fold_idx + 1}/5 complete in {time.perf_counter() - f_start:.2f}s")

    return {
        "oof_e18a": oof_e18a,
        "oof_svc_word": oof_svc_word,
        "oof_svc_char_style": oof_svc_char_style,
        "n_style_features": int(raw_style.shape[1]),
    }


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

    start_time = time.perf_counter()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(train_df["model"].unique().tolist())
    y_true = train_df["model"].values

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)
    print("Verification Passed: 0 prompt leakage across all 5 folds.")

    res = run_fold_models(train_df, splits, classes)
    oof_e18a = res["oof_e18a"]
    oof_svc_word = res["oof_svc_word"]
    oof_svc_cs = res["oof_svc_char_style"]

    # LOFO Dual-SVC blend (Word SVC + Char/Style SVC)
    oof_dual_svc, dual_weights = lofo_blend(oof_svc_word, oof_svc_cs, y_true, splits, classes)

    # LOFO Blend of E18-A (Typographic LogReg) + E18-B (Dual-SVC)
    oof_stage6_ens, ens_weights = lofo_blend(oof_e18a, oof_dual_svc, y_true, splits, classes)

    results = {}
    for name, probs in [
        ("E18-A_Typographic_LogReg", oof_e18a),
        ("E18-B1_Word_Calibrated_SVC", oof_svc_word),
        ("E18-B2_Char_Typo_Calibrated_SVC", oof_svc_cs),
        ("E18-B_Dual_SVC_LOFO", oof_dual_svc),
        ("E18-Ens_TypoLogReg_plus_DualSVC_LOFO", oof_stage6_ens),
    ]:
        preds = np.array(classes)[np.argmax(probs, axis=1)]
        m = evaluate_predictions(y_true, preds, classes)
        results[name] = {
            "balanced_accuracy": round(m["balanced_accuracy"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "accuracy": round(m["accuracy"], 5),
        }
        print(f"{name:38s} | BalAcc: {m['balanced_accuracy']:.4f} | MacroF1: {m['macro_f1']:.4f}")

    # Also test blending with Stage 4 Ens1 if available
    stage4_oof_path = OUTPUTS_DIR / "stage4_oof_predictions.csv"
    if stage4_oof_path.exists():
        s4_df = pd.read_csv(stage4_oof_path)
        prob_cols = [c for c in s4_df.columns if c.startswith("Ens1_prob_")]
        if len(prob_cols) == len(classes):
            oof_ens1 = s4_df[[f"Ens1_prob_{c}" for c in classes]].values
            m_ens1 = evaluate_predictions(y_true, np.array(classes)[np.argmax(oof_ens1, axis=1)], classes)
            results["Stage4_Ens1_Reference"] = {
                "balanced_accuracy": round(m_ens1["balanced_accuracy"], 5),
                "macro_f1": round(m_ens1["macro_f1"], 5),
                "accuracy": round(m_ens1["accuracy"], 5),
            }
            oof_combined, comb_weights = lofo_blend(oof_stage6_ens, oof_ens1, y_true, splits, classes)
            m_comb = evaluate_predictions(y_true, np.array(classes)[np.argmax(oof_combined, axis=1)], classes)
            results["E18-Ens_plus_Ens1_LOFO"] = {
                "balanced_accuracy": round(m_comb["balanced_accuracy"], 5),
                "macro_f1": round(m_comb["macro_f1"], 5),
                "accuracy": round(m_comb["accuracy"], 5),
                "selected_weights": comb_weights,
            }
            print(f"{'Stage4_Ens1_Reference':38s} | BalAcc: {m_ens1['balanced_accuracy']:.4f} | MacroF1: {m_ens1['macro_f1']:.4f}")
            print(f"{'E18-Ens_plus_Ens1_LOFO':38s} | BalAcc: {m_comb['balanced_accuracy']:.4f} | MacroF1: {m_comb['macro_f1']:.4f}")

    # Save OOF predictions & report
    oof_out = train_df[["id", "prompt_id", "model"]].copy()
    oof_out["pred_e18a"] = np.array(classes)[np.argmax(oof_e18a, axis=1)]
    oof_out["pred_dual_svc"] = np.array(classes)[np.argmax(oof_dual_svc, axis=1)]
    oof_out["pred_stage6_ens"] = np.array(classes)[np.argmax(oof_stage6_ens, axis=1)]
    for idx, c in enumerate(classes):
        oof_out[f"prob_{c}"] = oof_stage6_ens[:, idx]
    oof_out.to_csv(OUTPUTS_DIR / "stage6_oof_predictions.csv", index=False)

    payload = {
        "n_style_features": res["n_style_features"],
        "dual_svc_lofo_weights": dual_weights,
        "stage6_ens_lofo_weights": ens_weights,
        "runtime_sec": round(time.perf_counter() - start_time, 2),
        "experiments": results,
    }
    with open(REPORTS_DIR / "stage6_forensic_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nStage 6 complete in {payload['runtime_sec']}s. Saved to reports/stage6_forensic_results.json")


if __name__ == "__main__":
    main()
