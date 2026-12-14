"""
Phase 4 (V3 Clean Masked-Locked):
  1. Preserves locked classes (V1 GLM + CLM GPT-5.5/5.6) 100% without collision
  2. Runs Sinkhorn ONLY on unlocked rows & unlocked classes (exact marginal calibration)
  3. Runs Multi-Scale Prompt-Cluster Soft-Hungarian (tight + medium clusters) ONLY on unlocked rows & classes
  4. Applies high-precision, mass-preserving within-family structural residual (zero cross-family drift)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions
from src.phase1_postprocess import (
    discover_prompt_clusters,
    sinkhorn_calibrate,
    UpgradedSiblingResidual,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

LOCKED_CLASSES = {
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
}


def apply_masked_sinkhorn_and_hungarian(
    probs: np.ndarray,
    cur_preds: np.ndarray,
    classes: list[str],
    tight_clusters: np.ndarray,
    broad_clusters: np.ndarray,
    locked_classes: set[str] = LOCKED_CLASSES,
    sinkhorn_damping: float = 0.40,
    tight_alpha: float = 0.25,
    broad_alpha: float = 0.10,
    margin_gate: float = 0.25,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply Sinkhorn + Multi-Scale Soft-Hungarian strictly on unlocked rows and unlocked columns,
    preserving locked_classes predictions 100% untouched.
    """
    P = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    N, K = P.shape

    lock_row_mask = np.isin(cur_preds, list(locked_classes))
    unlocked_rows = np.where(~lock_row_mask)[0]
    unlocked_cols = np.array([i for i, c in enumerate(classes) if c not in locked_classes], dtype=np.int32)

    if len(unlocked_rows) == 0 or len(unlocked_cols) < 2:
        return P, cur_preds.copy()

    # Extract submatrix for unlocked rows & unlocked classes
    P_sub = P[np.ix_(unlocked_rows, unlocked_cols)].copy()
    P_sub /= np.maximum(P_sub.sum(axis=1, keepdims=True), eps)

    # 1. Exact Masked Sinkhorn on unlocked submatrix
    P_sub_cal = sinkhorn_calibrate(P_sub, temperature=1.0, damping=sinkhorn_damping, n_iters=25)

    # 2. Multi-scale Soft-Hungarian on unlocked submatrix
    def _hungarian_nudge(P_mat, cids_sub, alpha, m_gate):
        if alpha <= 0.0:
            return P_mat
        out = P_mat.copy()
        sorted_p = np.sort(out, axis=1)
        margins = sorted_p[:, -1] - sorted_p[:, -2]
        n_c = out.shape[1]
        u_cids, u_cnts = np.unique(cids_sub, return_counts=True)
        for cid, cnt in zip(u_cids, u_cnts):
            if cnt < 2 or cnt > n_c:
                continue
            idx = np.where(cids_sub == cid)[0]
            ri, ci = linear_sum_assignment(-np.log(np.clip(out[idx], eps, 1.0)))
            for r, col in zip(ri, ci):
                row_i = idx[r]
                if margins[row_i] < m_gate:
                    boost = np.zeros(n_c, dtype=np.float64)
                    boost[col] = 1.0
                    w = alpha * ((m_gate - margins[row_i]) / max(m_gate, eps))
                    out[row_i] = (1.0 - w) * out[row_i] + w * boost
        out /= np.maximum(out.sum(axis=1, keepdims=True), eps)
        return out

    P_sub_cal = _hungarian_nudge(P_sub_cal, tight_clusters[unlocked_rows], tight_alpha, margin_gate)
    P_sub_cal = _hungarian_nudge(P_sub_cal, broad_clusters[unlocked_rows], broad_alpha, margin_gate * 0.8)

    # Reconstruct full probability matrix & predictions
    P_out = P.copy()
    # Zero out locked classes on unlocked rows so argmax never steals a locked class
    row_mass = 1.0 - P_out[np.ix_(unlocked_rows, [i for i, c in enumerate(classes) if c in locked_classes])].sum(axis=1, keepdims=True)
    row_mass = np.clip(row_mass, 0.5, 1.0)
    P_out[np.ix_(unlocked_rows, unlocked_cols)] = P_sub_cal * row_mass

    new_preds = cur_preds.copy()
    unlocked_class_names = np.asarray(classes)[unlocked_cols]
    new_preds[unlocked_rows] = unlocked_class_names[P_sub_cal.argmax(axis=1)]
    return P_out, new_preds


def benchmark_v3_oof() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    oof_df = pd.read_csv(OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv")
    classes = sorted(train_df["model"].unique().tolist())
    prob_cols = [f"prob_{c}" for c in classes]
    base_probs = oof_df[prob_cols].to_numpy(dtype=np.float64)
    y_true = train_df["model"].to_numpy()
    texts = train_df["text"].fillna("").astype(str).tolist()

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    base_preds = np.asarray(classes)[base_probs.argmax(axis=1)]
    base_eval = evaluate_predictions(y_true, base_preds, classes)

    oof_v3_preds = np.empty(len(train_df), dtype=object)
    for tr_idx, va_idx in splits:
        # Within-family mass-preserving sibling residual (fold-safe)
        res_model = UpgradedSiblingResidual(classes, strength=0.08).fit(
            [texts[i] for i in tr_idx], y_true[tr_idx]
        )
        va_probs = res_model.predict_probs(base_probs[va_idx], [texts[i] for i in va_idx])

        # Prompt-centered log-probs on validation fold
        va_tight = discover_prompt_clusters([texts[i] for i in va_idx], sim_threshold=0.32)
        va_broad = discover_prompt_clusters([texts[i] for i in va_idx], sim_threshold=0.20)
        lp = np.log(np.clip(va_probs, 1e-12, 1.0))
        lp -= lp.mean(axis=1, keepdims=True)
        lp_c = lp.copy()
        for cid in np.unique(va_tight):
            m = va_tight == cid
            if m.sum() >= 2:
                lp_c[m] -= lp[m].mean(axis=0, keepdims=True)
        va_probs_c = softmax(0.80 * lp + 0.20 * lp_c, axis=1)

        cur_va_preds = np.asarray(classes)[va_probs_c.argmax(axis=1)]
        _, final_va_preds = apply_masked_sinkhorn_and_hungarian(
            va_probs_c,
            cur_va_preds,
            classes,
            va_tight,
            va_broad,
        )
        oof_v3_preds[va_idx] = final_va_preds

    v3_eval = evaluate_predictions(y_true, oof_v3_preds, classes)
    summary = {
        "base_balanced_accuracy": base_eval["balanced_accuracy"],
        "v3_masked_locked_balanced_accuracy": v3_eval["balanced_accuracy"],
        "v3_macro_f1": v3_eval["macro_f1"],
        "net_gain": round(v3_eval["balanced_accuracy"] - base_eval["balanced_accuracy"], 5),
    }
    (REPORTS_DIR / "phase4_v3_oof_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Base: {base_eval['balanced_accuracy']:.5f} -> V3 Masked-Locked: {v3_eval['balanced_accuracy']:.5f} ({summary['net_gain']:+.5f})")
    return summary


if __name__ == "__main__":
    benchmark_v3_oof()
