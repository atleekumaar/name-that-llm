"""
Step 1 & Step 2 Local Verification:
  - Step 1: word + char_wb TF-IDF prompt clustering + guarded Hungarian assignment (0789 recipe)
  - Step 2: Multi-view (word + char_wb + SVD-256 dense semantic projection) clustering + Sinkhorn + Hungarian
Evaluates both Cluster ARI against true prompt_id AND 5-fold StratifiedGroupKFold OOF Balanced Accuracy.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions
from src.phase1_postprocess import sinkhorn_calibrate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_multiview_similarity_clusters(
    texts: list[str],
    thr: float = 0.14,
    group_cap: int = 18,
    lo: int = 14,
    hi: int = 20,
    use_svd: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Discover prompt clusters from response texts alone using:
      - Word (1,2) TF-IDF cosine
      - Char_wb (3,5) TF-IDF cosine
      - Optional SVD-256 dense semantic cosine (Step 2)
    Returns (cluster_ids, mean_within_cluster_sim).
    """
    n = len(texts)
    clean_texts = [str(t)[:1600] for t in texts]

    vec_w = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=40000,
        stop_words="english",
        sublinear_tf=True,
    )
    Xw = normalize(vec_w.fit_transform(clean_texts), norm="l2")

    vec_c = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=30000,
        sublinear_tf=True,
    )
    Xc = normalize(vec_c.fit_transform(clean_texts), norm="l2")

    if use_svd and n > 260:
        svd = TruncatedSVD(n_components=min(256, Xw.shape[1] - 1, n - 1), random_state=42)
        Xs = normalize(svd.fit_transform(Xw), norm="l2")
    else:
        Xs = None

    cids = -np.ones(n, dtype=np.int32)
    cid = 0
    within_sims = []
    block = 512

    for s in range(0, n, block):
        e = min(n, s + block)
        sim_w = (Xw[s:e] @ Xw.T).toarray()
        sim_c = (Xc[s:e] @ Xc.T).toarray()
        sim = 0.5 * sim_w + 0.5 * sim_c
        if Xs is not None:
            sim_s = Xs[s:e] @ Xs.T
            sim = 0.70 * sim + 0.30 * sim_s

        for li in range(e - s):
            i = s + li
            if cids[i] != -1:
                continue
            row_sim = sim[li]
            nbrs = np.where((row_sim >= thr) & (cids == -1))[0]
            if len(nbrs) == 0:
                cids[i] = cid
                cid += 1
                continue
            # Sort descending by similarity and cap at group_cap
            order = np.argsort(row_sim[nbrs])[::-1]
            chosen = nbrs[order[:group_cap]]
            if len(chosen) < lo:
                # Keep as singleton/small cluster if below lo (won't force noisy Hungarian)
                for j in chosen:
                    cids[j] = cid
                cid += 1
            else:
                chosen = chosen[:hi]
                for j in chosen:
                    cids[j] = cid
                within_sims.append(float(row_sim[chosen].mean()))
                cid += 1

    mean_sim = float(np.mean(within_sims)) if within_sims else 0.0
    return cids, mean_sim


def guarded_cluster_hungarian(
    probs: np.ndarray,
    cur_preds: np.ndarray,
    classes: list[str],
    cids: np.ndarray,
    lo: int = 14,
    hi: int = 20,
    anchor_bonus: float = 0.35,
    margin_thr: float = 1.0,
    max_changed_share: float = 0.35,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Solve exact Hungarian assignment inside valid prompt clusters (lo <= size <= hi),
    with anchor_bonus preserving strong upstream model votes (ATLAS / CLM / V1)
    and max_changed_share safety guard.
    """
    P = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    log_p = np.log(P)

    # Anchor bonus for current winning predictions (e.g., from cross_review / ATLAS / CLM)
    c2i = {c: i for i, c in enumerate(classes)}
    for r, pred in enumerate(cur_preds):
        if pred in c2i:
            log_p[r, c2i[pred]] += anchor_bonus

    sorted_lp = np.sort(log_p, axis=1)
    margins = sorted_lp[:, -1] - sorted_lp[:, -2]
    new_preds = cur_preds.copy()

    u_cids, u_cnts = np.unique(cids, return_counts=True)
    for cid, cnt in zip(u_cids, u_cnts):
        if cnt < lo or cnt > hi:
            continue
        idx = np.where(cids == cid)[0]
        # Build cost matrix of shape (cnt, K)
        cost = -log_p[idx]
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            row_i = idx[r]
            if margins[row_i] < margin_thr:
                new_preds[row_i] = classes[c]

    changed_share = float(np.mean(new_preds != cur_preds))
    if changed_share > max_changed_share:
        return cur_preds.copy()
    return new_preds


def benchmark_step1_and_step2() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    oof_df = pd.read_csv(OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv")
    classes = sorted(train_df["model"].unique().tolist())
    prob_cols = [f"prob_{c}" for c in classes]
    base_probs = oof_df[prob_cols].to_numpy(dtype=np.float64)
    y_true = train_df["model"].to_numpy()
    texts = train_df["text"].fillna("").astype(str).tolist()
    true_prompts = train_df["prompt_id"].to_numpy()

    base_preds = np.asarray(classes)[base_probs.argmax(axis=1)]
    base_eval = evaluate_predictions(y_true, base_preds, classes)

    # Evaluate clustering quality vs true prompt_id on full train_df (unsupervised, no labels used)
    cids_s1, sim_s1 = build_multiview_similarity_clusters(texts, thr=0.12, use_svd=False)
    ari_s1 = float(adjusted_rand_score(true_prompts, cids_s1))

    cids_s2, sim_s2 = build_multiview_similarity_clusters(texts, thr=0.15, use_svd=True)
    ari_s2 = float(adjusted_rand_score(true_prompts, cids_s2))

    # Fold-wise OOF evaluation (clusters discovered per validation fold independently)
    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    oof_s1 = np.empty(len(train_df), dtype=object)
    oof_s2 = np.empty(len(train_df), dtype=object)

    for _, va_idx in splits:
        va_texts = [texts[i] for i in va_idx]
        va_probs = sinkhorn_calibrate(base_probs[va_idx], temperature=1.0, damping=0.45)
        va_cur = np.asarray(classes)[va_probs.argmax(axis=1)]

        va_c1, _ = build_multiview_similarity_clusters(va_texts, thr=0.12, use_svd=False)
        oof_s1[va_idx] = guarded_cluster_hungarian(va_probs, va_cur, classes, va_c1, lo=10, hi=20, anchor_bonus=0.25)

        va_c2, _ = build_multiview_similarity_clusters(va_texts, thr=0.15, use_svd=True)
        oof_s2[va_idx] = guarded_cluster_hungarian(va_probs, va_cur, classes, va_c2, lo=10, hi=20, anchor_bonus=0.25)

    eval_s1 = evaluate_predictions(y_true, oof_s1, classes)
    eval_s2 = evaluate_predictions(y_true, oof_s2, classes)

    summary = {
        "base_bal_acc": base_eval["balanced_accuracy"],
        "step1_word_char": {
            "cluster_ari_vs_prompt_id": round(ari_s1, 4),
            "mean_within_sim": round(sim_s1, 4),
            "oof_bal_acc": eval_s1["balanced_accuracy"],
            "oof_macro_f1": eval_s1["macro_f1"],
            "gain": round(eval_s1["balanced_accuracy"] - base_eval["balanced_accuracy"], 5),
        },
        "step2_multiview_svd": {
            "cluster_ari_vs_prompt_id": round(ari_s2, 4),
            "mean_within_sim": round(sim_s2, 4),
            "oof_bal_acc": eval_s2["balanced_accuracy"],
            "oof_macro_f1": eval_s2["macro_f1"],
            "gain": round(eval_s2["balanced_accuracy"] - base_eval["balanced_accuracy"], 5),
        },
    }
    (REPORTS_DIR / "step1_step2_oof_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    benchmark_step1_and_step2()
