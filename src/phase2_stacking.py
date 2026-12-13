"""
Phase 2: 2nd-Level Meta-Stacking with Prompt-Centered Logits,
Uncertainty/Entropy Features, and Structural Stylometry.

Evaluated strictly on 5-fold StratifiedGroupKFold(prompt_id, random_state=42)
with zero prompt_id leakage (prompt clusters discovered from text alone).
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions
from src.stylometric_features import StylometricFeatureExtractor
from src.phase1_postprocess import (
    discover_prompt_clusters,
    extract_upgraded_sibling_features,
    sinkhorn_calibrate,
    prompt_cluster_hungarian,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"


def probs_to_meta_features(
    probs_list: list[np.ndarray],
    cluster_ids: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Build rich meta-features from a list of (N, K) probability matrices:
      1. Raw log-probabilities (centered per row)
      2. Prompt-cluster-centered log-probabilities (removes prompt/topic bias)
      3. Per-model uncertainty: Shannon entropy, top-1 prob, top1-top2 margin
    """
    blocks = []
    for P in probs_list:
        P_clip = np.clip(np.asarray(P, dtype=np.float64), eps, 1.0)
        P_clip /= P_clip.sum(axis=1, keepdims=True)
        log_p = np.log(P_clip)
        log_p = log_p - log_p.mean(axis=1, keepdims=True)

        # Prompt-cluster centering (computed only within the given split's clusters)
        centered = log_p.copy()
        for cid in np.unique(cluster_ids):
            mask = cluster_ids == cid
            if mask.sum() >= 2:
                centered[mask] -= log_p[mask].mean(axis=0, keepdims=True)

        sorted_p = np.sort(P_clip, axis=1)
        margin = (sorted_p[:, -1] - sorted_p[:, -2])[:, None]
        max_p = sorted_p[:, -1][:, None]
        entropy = (-np.sum(P_clip * np.log(P_clip), axis=1))[:, None]

        blocks.extend([log_p, centered, margin, max_p, entropy])

    return np.hstack(blocks)


def load_available_oofs(classes: list[str]) -> list[tuple[str, np.ndarray]]:
    """Load all aligned 18-class OOF probability matrices from outputs/."""
    prob_cols = [f"prob_{c}" for c in classes]
    candidates = [
        ("Stage6_OpenPool", OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv"),
        ("Stage6_Forensic", OUTPUTS_DIR / "stage6_oof_predictions.csv"),
        ("Stage5_E15_DistilBERT", OUTPUTS_DIR / "stage5_oof_predictions.csv"),
        ("Stage5_E16_DeBERTa", OUTPUTS_DIR / "stage5_e16_oof_predictions.csv"),
        ("Stage5_E17_A2_StyleFusion", OUTPUTS_DIR / "stage5_e17_a2_oof_predictions.csv"),
    ]
    loaded = []
    for name, path in candidates:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if all(col in df.columns for col in prob_cols):
            mat = df[prob_cols].to_numpy(dtype=np.float64)
            loaded.append((name, mat))
    return loaded


def run_phase2_stacking() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(train_df["model"].unique().tolist())
    y_true = train_df["model"].to_numpy()
    texts = train_df["text"].fillna("").astype(str).tolist()

    oofs = load_available_oofs(classes)
    assert len(oofs) >= 2, f"Need at least 2 OOF matrices, found {len(oofs)}"
    print("Loaded OOF models:", [name for name, _ in oofs])

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    # Extract instance-level stylometric + structural features (zero cross-sample leakage)
    style_base = StylometricFeatureExtractor().transform(texts)
    style_struct = extract_upgraded_sibling_features(texts)
    X_style_all = np.hstack([style_base, style_struct])
    X_style_all = np.nan_to_num(X_style_all, nan=0.0, posinf=0.0, neginf=0.0)

    probs_list = [mat for _, mat in oofs]
    best_single_name, best_single_mat = max(
        oofs,
        key=lambda item: evaluate_predictions(y_true, np.asarray(classes)[item[1].argmax(1)], classes)["balanced_accuracy"],
    )
    best_single_eval = evaluate_predictions(y_true, np.asarray(classes)[best_single_mat.argmax(1)], classes)

    # Fold-safe 2nd-level meta-stacking (LOFO C tuning)
    c_grid = [0.005, 0.02, 0.05]
    oof_stacked = np.zeros((len(train_df), len(classes)), dtype=np.float64)
    selected_c = []

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        print(f"Stacking Fold {fold_i + 1}/5...", flush=True)
        tr_clusters = discover_prompt_clusters([texts[i] for i in tr_idx])
        va_clusters = discover_prompt_clusters([texts[i] for i in va_idx])

        X_tr_meta = probs_to_meta_features([m[tr_idx] for m in probs_list], tr_clusters)
        X_va_meta = probs_to_meta_features([m[va_idx] for m in probs_list], va_clusters)

        X_tr = np.hstack([X_tr_meta, X_style_all[tr_idx]])
        X_va = np.hstack([X_va_meta, X_style_all[va_idx]])

        # Inner 3-group split on tr_idx for C selection
        best_c = 0.02
        best_inner_score = -1.0
        inner_cv = get_cv_splitter(n_splits=3, shuffle=True, random_state=42)
        tr_sub_df = train_df.iloc[tr_idx].reset_index(drop=True)
        inner_splits = list(inner_cv.split(tr_sub_df, tr_sub_df["model"], groups=tr_sub_df["prompt_id"]))

        for c_val in c_grid:
            inner_preds = np.empty(len(tr_idx), dtype=object)
            for itr, iva in inner_splits:
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=c_val, max_iter=300, tol=1e-3, class_weight="balanced", random_state=42),
                )
                clf.fit(X_tr[itr], y_true[tr_idx][itr])
                inner_preds[iva] = clf.predict(X_tr[iva])
            sc = evaluate_predictions(y_true[tr_idx], inner_preds, classes)["balanced_accuracy"]
            if sc > best_inner_score:
                best_inner_score = sc
                best_c = c_val

        selected_c.append({"fold": fold_i + 1, "C": best_c})
        final_clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=best_c, max_iter=400, tol=1e-3, class_weight="balanced", random_state=42),
        )
        final_clf.fit(X_tr, y_true[tr_idx])
        probs_va = final_clf.predict_proba(X_va)
        # Align columns to sorted classes
        col_map = [list(final_clf.classes_).index(c) for c in classes]
        oof_stacked[va_idx] = probs_va[:, col_map]

    stacked_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_stacked.argmax(1)], classes)

    # Blend Stacked Meta + Best Single OOF (LOFO weight selection) + Phase 1 Calibration
    w_grid = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    oof_blended = np.zeros_like(oof_stacked)
    oof_final = np.zeros_like(oof_stacked)
    selected_w = []

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        best_w = 0.5
        best_sc = -1.0
        for w in w_grid:
            cand = w * oof_stacked[tr_idx] + (1.0 - w) * best_single_mat[tr_idx]
            sc = evaluate_predictions(y_true[tr_idx], np.asarray(classes)[cand.argmax(1)], classes)["balanced_accuracy"]
            if sc > best_sc:
                best_sc = sc
                best_w = w
        selected_w.append({"fold": fold_i + 1, "stack_weight": best_w})
        oof_blended[va_idx] = best_w * oof_stacked[va_idx] + (1.0 - best_w) * best_single_mat[va_idx]

        va_clusters = discover_prompt_clusters([texts[i] for i in va_idx])
        sk_va = sinkhorn_calibrate(oof_blended[va_idx], temperature=1.0, damping=0.5)
        oof_final[va_idx] = prompt_cluster_hungarian(sk_va, va_clusters, alpha=0.25, margin_gate=0.25)

    blended_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_blended.argmax(1)], classes)
    final_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_final.argmax(1)], classes)

    # Save Phase 2 OOF predictions
    oof_out = train_df[["id", "prompt_id", "model"]].copy()
    oof_out["pred_model"] = np.asarray(classes)[oof_final.argmax(1)]
    for idx, c in enumerate(classes):
        oof_out[f"prob_{c}"] = oof_final[:, idx]
    oof_out_path = OUTPUTS_DIR / "phase2_stacked_oof_predictions.csv"
    oof_out.to_csv(oof_out_path, index=False)

    summary = {
        "oofs_used": [name for name, _ in oofs],
        "best_single_model": best_single_name,
        "best_single": {"balanced_accuracy": best_single_eval["balanced_accuracy"], "macro_f1": best_single_eval["macro_f1"]},
        "phase2_meta_stack": {
            "balanced_accuracy": stacked_eval["balanced_accuracy"],
            "macro_f1": stacked_eval["macro_f1"],
            "selected_c": selected_c,
        },
        "phase2_stack_plus_best_blend": {
            "balanced_accuracy": blended_eval["balanced_accuracy"],
            "macro_f1": blended_eval["macro_f1"],
            "selected_w": selected_w,
        },
        "phase2_plus_phase1_calibrated": {
            "balanced_accuracy": final_eval["balanced_accuracy"],
            "macro_f1": final_eval["macro_f1"],
        },
        "net_gain_over_best_single": round(final_eval["balanced_accuracy"] - best_single_eval["balanced_accuracy"], 5),
    }

    report_path = REPORTS_DIR / "phase2_oof_results.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 2 OOF Summary ===")
    print(f"Best Single ({best_single_name}): {best_single_eval['balanced_accuracy']:.5f}")
    print(f"Phase 2 Meta-Stack:               {stacked_eval['balanced_accuracy']:.5f}")
    print(f"Phase 2 Blend:                    {blended_eval['balanced_accuracy']:.5f}")
    print(f"Phase 2 + Phase 1 Calibrated:     {final_eval['balanced_accuracy']:.5f} ({summary['net_gain_over_best_single']:+.5f})")
    return summary


if __name__ == "__main__":
    run_phase2_stacking()
