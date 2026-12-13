"""
Phase 3: Non-Linear Tree + Linear Meta-Ensemble with Burstiness,
MATTR, Contraction Ratios, and Sibling Log-Odds Features.

Evaluated strictly on 5-fold StratifiedGroupKFold(prompt_id, random_state=42)
with zero prompt_id leakage.
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions
from src.stylometric_features import StylometricFeatureExtractor
from src.phase1_postprocess import (
    discover_prompt_clusters,
    extract_upgraded_sibling_features,
    sinkhorn_calibrate,
    prompt_cluster_hungarian,
)
from src.phase2_stacking import load_available_oofs, probs_to_meta_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
CONTRACTION_RE = re.compile(
    r"\b(?:don't|doesn't|didn't|won't|wouldn't|can't|couldn't|shouldn't|isn't|aren't|wasn't|weren't|it's|that's|there's|you're|we're|they're|i'm|i've|we've|you've|they've)\b",
    re.IGNORECASE,
)
FORMAL_EXP_RE = re.compile(
    r"\b(?:do not|does not|did not|will not|would not|cannot|can not|could not|should not|is not|are not|was not|were not|it is|that is|there is|you are|we are|they are|i am|i have|we have|you have|they have)\b",
    re.IGNORECASE,
)
PAREN_RE = re.compile(r"\([^)]{3,80}\)")


def _mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio (length-invariant lexical diversity)."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    ratios = []
    step = max(1, window // 5)
    for i in range(0, n - window + 1, step):
        seg = tokens[i : i + window]
        ratios.append(len(set(seg)) / window)
    return float(np.mean(ratios)) if ratios else 0.0


def extract_burstiness_and_contraction_features(texts: list[str]) -> np.ndarray:
    """
    Extract response burstiness, MATTR, contraction vs formal expansion ratios,
    punctuation entropy, and opening/closing sentence statistics.
    """
    punct_chars = (",", ".", ";", ":", "!", "?", "—", "-")
    rows = []
    for text in texts:
        s = str(text) if text is not None else ""
        tokens = [t.lower() for t in WORD_RE.findall(s)]
        n_tok = max(1, len(tokens))

        mattr_50 = _mattr(tokens, window=50)
        n_contr = len(CONTRACTION_RE.findall(s))
        n_formal = len(FORMAL_EXP_RE.findall(s))
        contr_rate = n_contr / n_tok
        formal_rate = n_formal / n_tok
        contr_ratio = n_contr / max(1, n_contr + n_formal)

        sents = [seg.strip() for seg in SENT_SPLIT_RE.split(s) if seg.strip()]
        sent_lens = np.array([len(WORD_RE.findall(seg)) for seg in sents] or [0], dtype=np.float64)
        s_mean = float(sent_lens.mean())
        s_std = float(sent_lens.std())
        sent_cv = s_std / max(1.0, s_mean)

        half = max(1, len(sent_lens) // 2)
        first_half_mean = float(sent_lens[:half].mean())
        second_half_mean = float(sent_lens[half:].mean()) if len(sent_lens) > half else first_half_mean
        half_shift = (second_half_mean - first_half_mean) / max(1.0, s_mean)

        open_len = float(sent_lens[0]) / max(1.0, s_mean)
        close_len = float(sent_lens[-1]) / max(1.0, s_mean)

        paras = [p.strip() for p in s.split("\n\n") if p.strip()]
        para_lens = np.array([len(p) for p in paras] or [0], dtype=np.float64)
        para_cv = float(para_lens.std()) / max(1.0, float(para_lens.mean()))

        p_counts = np.array([s.count(ch) for ch in punct_chars], dtype=np.float64)
        p_sum = p_counts.sum()
        if p_sum > 0:
            p_dist = p_counts / p_sum
            p_dist = p_dist[p_dist > 0]
            punct_entropy = float(-np.sum(p_dist * np.log(p_dist)))
        else:
            punct_entropy = 0.0

        paren_rate = len(PAREN_RE.findall(s)) / n_tok

        rows.append([
            mattr_50,
            contr_rate,
            formal_rate,
            contr_ratio,
            sent_cv,
            half_shift,
            open_len,
            close_len,
            para_cv,
            punct_entropy,
            paren_rate,
        ])
    return np.asarray(rows, dtype=np.float64)


SIBLING_PAIRS = [
    ("claude-opus-4-6", "claude-opus-4-8"),
    ("claude-opus-5", "claude-sonnet-5"),
    ("gemini-3.6-flash", "gemini-3.7-flash"),
    ("gemini-3.7-flash", "gemini-3.8-flash"),
    ("gpt-5.6-luna", "gpt-5.6-sol"),
    ("gpt-5.6-luna", "gpt-5.6-terra"),
    ("glm-5.3", "glm-5.3-flash"),
]


def compute_sibling_log_odds_features(
    probs_list: list[np.ndarray],
    classes: list[str],
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute pairwise within-family log-odds ratios for confused sibling pairs."""
    idx_map = {c: i for i, c in enumerate(classes)}
    cols = []
    for P in probs_list:
        log_p = np.log(np.clip(np.asarray(P, dtype=np.float64), eps, 1.0))
        for a, b in SIBLING_PAIRS:
            if a in idx_map and b in idx_map:
                cols.append((log_p[:, idx_map[a]] - log_p[:, idx_map[b]])[:, None])
    return np.hstack(cols) if cols else np.zeros((len(probs_list[0]), 0), dtype=np.float64)


def run_phase3_ensemble() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(train_df["model"].unique().tolist())
    y_true = train_df["model"].to_numpy()
    texts = train_df["text"].fillna("").astype(str).tolist()

    oofs = load_available_oofs(classes)
    assert len(oofs) >= 2, f"Need at least 2 OOF matrices, found {len(oofs)}"
    probs_list = [mat for _, mat in oofs]

    best_single_name, best_single_mat = max(
        oofs,
        key=lambda item: evaluate_predictions(y_true, np.asarray(classes)[item[1].argmax(1)], classes)["balanced_accuracy"],
    )
    best_single_eval = evaluate_predictions(y_true, np.asarray(classes)[best_single_mat.argmax(1)], classes)

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    # Instance-level stylometric + structural + burstiness features
    X_style = StylometricFeatureExtractor().transform(texts)
    X_struct = extract_upgraded_sibling_features(texts)
    X_burst = extract_burstiness_and_contraction_features(texts)
    X_sib_odds = compute_sibling_log_odds_features(probs_list, classes)
    X_inst = np.nan_to_num(np.hstack([X_style, X_struct, X_burst, X_sib_odds]), nan=0.0, posinf=0.0, neginf=0.0)

    oof_lr = np.zeros((len(train_df), len(classes)), dtype=np.float64)
    oof_hgb = np.zeros((len(train_df), len(classes)), dtype=np.float64)

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        print(f"Phase 3 Fold {fold_i + 1}/5...", flush=True)
        tr_clusters = discover_prompt_clusters([texts[i] for i in tr_idx])
        va_clusters = discover_prompt_clusters([texts[i] for i in va_idx])

        X_tr = np.hstack([probs_to_meta_features([m[tr_idx] for m in probs_list], tr_clusters), X_inst[tr_idx]])
        X_va = np.hstack([probs_to_meta_features([m[va_idx] for m in probs_list], va_clusters), X_inst[va_idx]])

        # Model 1: Regularized Logistic Regression Meta
        lr_clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.02, max_iter=400, tol=1e-3, class_weight="balanced", random_state=42),
        )
        lr_clf.fit(X_tr, y_true[tr_idx])
        pr_lr = lr_clf.predict_proba(X_va)
        oof_lr[va_idx] = pr_lr[:, [list(lr_clf.classes_).index(c) for c in classes]]

        # Model 2: Non-Linear HistGradientBoosting Meta
        sw = compute_sample_weight("balanced", y_true[tr_idx])
        hgb_clf = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42 + fold_i,
        )
        hgb_clf.fit(X_tr, y_true[tr_idx], sample_weight=sw)
        pr_hgb = hgb_clf.predict_proba(X_va)
        oof_hgb[va_idx] = pr_hgb[:, [list(hgb_clf.classes_).index(c) for c in classes]]

    lr_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_lr.argmax(1)], classes)
    hgb_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_hgb.argmax(1)], classes)

    # LOFO weight selection across (best_single, oof_lr, oof_hgb) + Phase 1 calibration
    oof_blend = np.zeros_like(oof_lr)
    oof_final = np.zeros_like(oof_lr)
    selected_weights = []

    weight_grid = [
        (w_s, w_l, round(1.0 - w_s - w_l, 2))
        for w_s in [0.4, 0.5, 0.6, 0.7]
        for w_l in [0.1, 0.2, 0.3, 0.4]
        if w_s + w_l <= 0.95
    ]

    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        best_w = (0.5, 0.25, 0.25)
        best_sc = -1.0
        for w_s, w_l, w_h in weight_grid:
            cand = w_s * best_single_mat[tr_idx] + w_l * oof_lr[tr_idx] + w_h * oof_hgb[tr_idx]
            sc = evaluate_predictions(y_true[tr_idx], np.asarray(classes)[cand.argmax(1)], classes)["balanced_accuracy"]
            if sc > best_sc:
                best_sc = sc
                best_w = (w_s, w_l, w_h)
        selected_weights.append({"fold": fold_i + 1, "w_single": best_w[0], "w_lr": best_w[1], "w_hgb": best_w[2]})

        oof_blend[va_idx] = (
            best_w[0] * best_single_mat[va_idx]
            + best_w[1] * oof_lr[va_idx]
            + best_w[2] * oof_hgb[va_idx]
        )
        va_clusters = discover_prompt_clusters([texts[i] for i in va_idx])
        sk_va = sinkhorn_calibrate(oof_blend[va_idx], temperature=1.0, damping=0.5)
        oof_final[va_idx] = prompt_cluster_hungarian(sk_va, va_clusters, alpha=0.25, margin_gate=0.25)

    blend_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_blend.argmax(1)], classes)
    final_eval = evaluate_predictions(y_true, np.asarray(classes)[oof_final.argmax(1)], classes)

    oof_out = train_df[["id", "prompt_id", "model"]].copy()
    oof_out["pred_model"] = np.asarray(classes)[oof_final.argmax(1)]
    for idx, c in enumerate(classes):
        oof_out[f"prob_{c}"] = oof_final[:, idx]
    oof_out.to_csv(OUTPUTS_DIR / "phase3_oof_predictions.csv", index=False)

    summary = {
        "oofs_used": [name for name, _ in oofs],
        "best_single_model": best_single_name,
        "best_single": {"balanced_accuracy": best_single_eval["balanced_accuracy"], "macro_f1": best_single_eval["macro_f1"]},
        "phase3_lr_meta": {"balanced_accuracy": lr_eval["balanced_accuracy"], "macro_f1": lr_eval["macro_f1"]},
        "phase3_hgb_meta": {"balanced_accuracy": hgb_eval["balanced_accuracy"], "macro_f1": hgb_eval["macro_f1"]},
        "phase3_lofo_blend": {
            "balanced_accuracy": blend_eval["balanced_accuracy"],
            "macro_f1": blend_eval["macro_f1"],
            "selected_weights": selected_weights,
        },
        "phase3_calibrated_final": {
            "balanced_accuracy": final_eval["balanced_accuracy"],
            "macro_f1": final_eval["macro_f1"],
        },
        "net_gain_over_best_single": round(final_eval["balanced_accuracy"] - best_single_eval["balanced_accuracy"], 5),
    }
    (REPORTS_DIR / "phase3_oof_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 3 OOF Summary ===")
    print(f"Best Single ({best_single_name}): {best_single_eval['balanced_accuracy']:.5f}")
    print(f"Phase 3 LR Meta:                  {lr_eval['balanced_accuracy']:.5f}")
    print(f"Phase 3 HGB Meta:                 {hgb_eval['balanced_accuracy']:.5f}")
    print(f"Phase 3 LOFO Blend:               {blend_eval['balanced_accuracy']:.5f}")
    print(f"Phase 3 + Phase 1 Calibrated:     {final_eval['balanced_accuracy']:.5f} ({summary['net_gain_over_best_single']:+.5f})")
    return summary


if __name__ == "__main__":
    run_phase3_ensemble()
