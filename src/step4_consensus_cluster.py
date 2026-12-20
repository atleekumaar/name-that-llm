"""
Step 4: Multi-Threshold Consensus Hungarian + Upper-Bounded Small-Cluster Sinkhorn.
  - Multi-threshold clustering (e.g. thr in (0.11, 0.13, 0.16)) smooths cluster boundaries
  - Upper-bounded Sinkhorn on small clusters (2 <= size <= 13) prevents model repetition
  - Exact Hungarian on large clusters (14 <= size <= 20)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions
from src.phase1_postprocess import sinkhorn_calibrate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"


def compute_multiview_similarity_matrix(
    texts: list[str],
    dense_embeddings: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix combining:
      - word (1,2) TF-IDF
      - char_wb (3,5) TF-IDF
      - dense semantic embeddings (Qwen3-Embedding-8B on Kaggle GPU, or SVD-256 fallback)
    """
    n = len(texts)
    clean_t = [str(t)[:1600] for t in texts]

    Xw = normalize(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000,
            stop_words="english",
            sublinear_tf=True,
        ).fit_transform(clean_t),
        norm="l2",
    )
    Xc = normalize(
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=30000,
            sublinear_tf=True,
        ).fit_transform(clean_t),
        norm="l2",
    )

    if dense_embeddings is not None:
        Xs = normalize(np.asarray(dense_embeddings, dtype=np.float32), norm="l2")
    elif n > 260:
        Xs = normalize(
            TruncatedSVD(n_components=min(256, Xw.shape[1] - 1, n - 1), random_state=42)
            .fit_transform(Xw)
            .astype(np.float32),
            norm="l2",
        )
    else:
        Xs = None

    sim = (0.5 * (Xw @ Xw.T).toarray() + 0.5 * (Xc @ Xc.T).toarray()).astype(np.float32)
    if Xs is not None:
        sim = 0.65 * sim + 0.35 * (Xs @ Xs.T)
    return sim


def cluster_from_similarity(
    sim: np.ndarray,
    thr: float,
    group_cap: int = 18,
    lo: int = 2,
    hi: int = 20,
) -> np.ndarray:
    """Greedy capped clustering from precomputed similarity matrix."""
    n = sim.shape[0]
    cids = -np.ones(n, dtype=np.int32)
    cid = 0
    for i in range(n):
        if cids[i] != -1:
            continue
        rs = sim[i]
        nbrs = np.where((rs >= thr) & (cids == -1))[0]
        if len(nbrs) == 0:
            cids[i] = cid
            cid += 1
            continue
        order = np.argsort(rs[nbrs])[::-1]
        chosen = nbrs[order[:group_cap]]
        if len(chosen) < lo:
            cids[i] = cid
            cid += 1
        else:
            for j in chosen[:hi]:
                cids[j] = cid
            cid += 1
    return cids


def upper_bounded_cluster_sinkhorn(
    P: np.ndarray,
    cids: np.ndarray,
    min_size: int = 2,
    max_size: int = 13,
    n_iters: int = 12,
    damping: float = 0.35,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    For small/medium clusters (2 <= size <= 13), enforce soft capacity constraint
    sum_{i in C} P[i, c] <= 1.0 (at most 1 instance per model per prompt cluster),
    while keeping row sums equal to 1.0.
    """
    out = np.clip(np.asarray(P, dtype=np.float64), eps, 1.0)
    out /= out.sum(axis=1, keepdims=True)

    u_cids, u_cnts = np.unique(cids, return_counts=True)
    for cid, cnt in zip(u_cids, u_cnts):
        if cnt < min_size or cnt > max_size:
            continue
        idx = np.where(cids == cid)[0]
        sub = out[idx].copy()
        for _ in range(n_iters):
            col_sums = sub.sum(axis=0, keepdims=True)
            scale = np.minimum(1.0, 1.0 / np.maximum(col_sums, eps))
            sub *= scale
            sub /= np.maximum(sub.sum(axis=1, keepdims=True), eps)
        out[idx] = (1.0 - damping) * out[idx] + damping * sub
        out[idx] /= np.maximum(out[idx].sum(axis=1, keepdims=True), eps)
    return out


def consensus_cluster_hungarian(
    probs: np.ndarray,
    cur_preds: np.ndarray,
    classes: list[str],
    sim: np.ndarray,
    thresholds: tuple[float, ...] = (0.11, 0.13, 0.16),
    lo: int = 14,
    hi: int = 20,
    anchor_bonus: float = 0.35,
    vote_boost: float = 0.45,
    max_changed_share: float = 0.35,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    1. Apply upper-bounded Sinkhorn on small clusters (2..13) at median threshold
    2. Accumulate soft Hungarian assignment votes across multiple thresholds
    3. Finalize predictions with anchor preservation and max_changed_share guard
    """
    P = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    N, K = P.shape

    mid_thr = thresholds[len(thresholds) // 2]
    cids_mid = cluster_from_similarity(sim, thr=mid_thr, lo=2, hi=hi)
    P = upper_bounded_cluster_sinkhorn(P, cids_mid, min_size=2, max_size=max(2, lo - 1))

    log_p = np.log(np.clip(P, eps, 1.0))
    c2i = {c: i for i, c in enumerate(classes)}
    for r, pr in enumerate(cur_preds):
        if pr in c2i:
            log_p[r, c2i[pr]] += anchor_bonus

    vote_mat = np.zeros((N, K), dtype=np.float64)
    vote_counts = np.zeros(N, dtype=np.float64)

    for thr in thresholds:
        cids = cluster_from_similarity(sim, thr=thr, lo=lo, hi=hi)
        u_cids, u_cnts = np.unique(cids, return_counts=True)
        for cid, cnt in zip(u_cids, u_cnts):
            if cnt < lo or cnt > hi:
                continue
            idx = np.where(cids == cid)[0]
            ri, ci = linear_sum_assignment(-log_p[idx])
            for r, c in zip(ri, ci):
                vote_mat[idx[r], c] += 1.0
                vote_counts[idx[r]] += 1.0

    consensus_lp = log_p.copy()
    active = vote_counts > 0
    consensus_lp[active] += vote_boost * (vote_mat[active] / vote_counts[active, None])

    new_preds = np.asarray(classes)[consensus_lp.argmax(axis=1)]
    if float(np.mean(new_preds != cur_preds)) > max_changed_share:
        return cur_preds.copy()
    return new_preds


def benchmark_step4_consensus() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    oof_df = pd.read_csv(OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv")
    classes = sorted(train_df["model"].unique().tolist())
    prob_cols = [f"prob_{c}" for c in classes]
    base_probs = oof_df[prob_cols].to_numpy(dtype=np.float64)
    y_true = train_df["model"].to_numpy()
    texts = train_df["text"].fillna("").astype(str).tolist()

    base_preds = np.asarray(classes)[base_probs.argmax(axis=1)]
    base_eval = evaluate_predictions(y_true, base_preds, classes)

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    oof_s4 = np.empty(len(train_df), dtype=object)
    for fold_i, (_, va_idx) in enumerate(splits):
        va_texts = [texts[i] for i in va_idx]
        va_probs = sinkhorn_calibrate(base_probs[va_idx], temperature=1.0, damping=0.45)
        va_cur = np.asarray(classes)[va_probs.argmax(axis=1)]
        sim = compute_multiview_similarity_matrix(va_texts)
        oof_s4[va_idx] = consensus_cluster_hungarian(
            va_probs,
            va_cur,
            classes,
            sim,
            thresholds=(0.11, 0.13, 0.16),
            lo=10,
            hi=20,
            anchor_bonus=0.25,
            vote_boost=0.50,
            max_changed_share=0.50,
        )

    eval_s4 = evaluate_predictions(y_true, oof_s4, classes)
    summary = {
        "base_bal_acc": base_eval["balanced_accuracy"],
        "step4_consensus_bal_acc": eval_s4["balanced_accuracy"],
        "step4_macro_f1": eval_s4["macro_f1"],
        "net_gain": round(eval_s4["balanced_accuracy"] - base_eval["balanced_accuracy"], 5),
    }
    (REPORTS_DIR / "step4_consensus_oof_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    benchmark_step4_consensus()
