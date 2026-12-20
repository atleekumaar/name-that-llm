"""
Step 5: Mutual-kNN Agglomerative Clustering + Test-Time Self-Training + Temperature Alignment.
  - Upgrade B: Mutual-kNN graph + Average-Linkage Agglomerative splitting (eliminates chaining)
  - Upgrade C: High-confidence Test-Time Self-Training (margin >= 1.25, class-balanced cap)
  - Upgrade D: Specialist Temperature Alignment prior to Sinkhorn + Consensus Hungarian
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions
from src.phase1_postprocess import sinkhorn_calibrate
from src.step4_consensus_cluster import (
    compute_multiview_similarity_matrix,
    upper_bounded_cluster_sinkhorn,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"


def mutual_knn_agglomerative_clusters(
    sim: np.ndarray,
    k: int = 20,
    min_thr: float = 0.11,
    max_cluster_size: int = 18,
) -> np.ndarray:
    """
    Upgrade B: Build a Mutual-kNN similarity graph (i in top-k(j) AND j in top-k(i))
    above min_thr to prevent single-link chaining, then split any connected component
    exceeding max_cluster_size via Average-Linkage Agglomerative Clustering.
    """
    n = sim.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int32)

    eff_k = min(k, n - 1)
    S = np.asarray(sim, dtype=np.float32).copy()
    np.fill_diagonal(S, -1.0)

    # Top-k neighbor mask per row
    top_idx = np.argpartition(-S, kth=eff_k - 1, axis=1)[:, :eff_k]
    knn_mask = np.zeros((n, n), dtype=bool)
    rows = np.arange(n)[:, None]
    knn_mask[rows, top_idx] = True

    mutual = knn_mask & knn_mask.T & (S >= min_thr)
    _, comp_labels = connected_components(mutual.astype(np.int8), directed=False)

    final_cids = -np.ones(n, dtype=np.int32)
    next_cid = 0

    for comp_id in np.unique(comp_labels):
        idx = np.where(comp_labels == comp_id)[0]
        m = len(idx)
        if m <= max_cluster_size:
            final_cids[idx] = next_cid
            next_cid += 1
        else:
            # Split oversized component using Average-Linkage Agglomerative Clustering
            n_sub = int(np.ceil(m / max_cluster_size))
            dist = np.clip(1.0 - S[np.ix_(idx, idx)], 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            agg = AgglomerativeClustering(
                n_clusters=n_sub,
                metric="precomputed",
                linkage="average",
            )
            sub_labels = agg.fit_predict(dist)
            for sl in np.unique(sub_labels):
                sub_idx = idx[sub_labels == sl]
                final_cids[sub_idx] = next_cid
                next_cid += 1

    return final_cids


def test_time_self_train_logprobs(
    train_texts: list[str],
    train_labels: np.ndarray,
    test_texts: list[str],
    test_probs: np.ndarray,
    classes: list[str],
    margin_thr: float = 1.25,
    max_pseudo_per_class: int = 80,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Upgrade C: Fit a class-balanced char_wb TF-IDF + word TF-IDF linear head on
    official train.csv + high-confidence test pseudo-labels (margin >= margin_thr).
    Returns centered log-probabilities of shape (len(test_texts), len(classes)).
    """
    P = np.clip(np.asarray(test_probs, dtype=np.float64), eps, 1.0)
    P /= P.sum(axis=1, keepdims=True)
    log_p = np.log(P)
    sorted_lp = np.sort(log_p, axis=1)
    margins = sorted_lp[:, -1] - sorted_lp[:, -2]
    pred_idx = P.argmax(axis=1)

    # Select balanced high-confidence pseudo-labeled test indices
    pseudo_idx = []
    for c_i in range(len(classes)):
        cand = np.where((pred_idx == c_i) & (margins >= margin_thr))[0]
        if len(cand) > 0:
            top_cand = cand[np.argsort(-margins[cand])[:max_pseudo_per_class]]
            pseudo_idx.extend(top_cand.tolist())

    fit_texts = list(train_texts) + [test_texts[i] for i in pseudo_idx]
    fit_y = np.concatenate([
        np.asarray(train_labels),
        np.asarray(classes)[pred_idx[pseudo_idx]],
    ]) if pseudo_idx else np.asarray(train_labels)

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=25000,
        sublinear_tf=True,
    )
    X_fit = vec.fit_transform([str(t)[:1600] for t in fit_texts])
    X_te = vec.transform([str(t)[:1600] for t in test_texts])

    clf = LogisticRegression(
        C=0.4,
        max_iter=350,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_fit, fit_y)
    pr = clf.predict_proba(X_te)
    col_map = [list(clf.classes_).index(c) for c in classes]
    pr = pr[:, col_map]
    st_lp = np.log(np.clip(pr, eps, 1.0))
    st_lp -= st_lp.mean(axis=1, keepdims=True)
    return st_lp


def run_step5_pipeline(
    train_texts: list[str],
    train_labels: np.ndarray,
    test_texts: list[str],
    test_probs: np.ndarray,
    classes: list[str],
    sim: np.ndarray,
    temperature: float = 1.15,
    self_train_weight: float = 0.08,
    anchor_bonus: float = 0.30,
    vote_boost: float = 0.50,
    max_changed_share: float = 0.45,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Full Step 5 inference/post-processing:
      1. Temperature Alignment + Sinkhorn (Upgrade D)
      2. High-confidence Test-Time Self-Training blend (Upgrade C)
      3. Multi-threshold Mutual-kNN Agglomerative Consensus Hungarian + Small-Cluster Sinkhorn (Upgrade B)
    """
    P_raw = np.clip(np.asarray(test_probs, dtype=np.float64), eps, 1.0)
    cur_preds = np.asarray(classes)[P_raw.argmax(axis=1)]
    N, K = P_raw.shape

    # Upgrade D: Temperature alignment + Sinkhorn
    P_cal = sinkhorn_calibrate(P_raw, temperature=temperature, damping=0.45, n_iters=25)

    # Upgrade C: Test-time self-training blend
    if self_train_weight > 0.0:
        st_lp = test_time_self_train_logprobs(
            train_texts, train_labels, test_texts, P_cal, classes
        )
        cal_lp = np.log(np.clip(P_cal, eps, 1.0))
        cal_lp -= cal_lp.mean(axis=1, keepdims=True)
        P_cal = softmax((1.0 - self_train_weight) * cal_lp + self_train_weight * st_lp, axis=1)

    # Upgrade B: Mutual-kNN + Agglomerative clusters across 3 thresholds
    cids_mid = mutual_knn_agglomerative_clusters(sim, k=20, min_thr=0.13, max_cluster_size=18)
    P_cal = upper_bounded_cluster_sinkhorn(P_cal, cids_mid, min_size=2, max_size=13)

    log_p = np.log(np.clip(P_cal, eps, 1.0))
    c2i = {c: i for i, c in enumerate(classes)}
    for r, pr in enumerate(cur_preds):
        if pr in c2i:
            log_p[r, c2i[pr]] += anchor_bonus

    vote_mat = np.zeros((N, K), dtype=np.float64)
    vote_counts = np.zeros(N, dtype=np.float64)

    for thr in (0.10, 0.13, 0.16):
        cids = mutual_knn_agglomerative_clusters(sim, k=20, min_thr=thr, max_cluster_size=18)
        u_cids, u_cnts = np.unique(cids, return_counts=True)
        for cid, cnt in zip(u_cids, u_cnts):
            if cnt < 10 or cnt > 20:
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
        return P_cal, cur_preds
    return softmax(consensus_lp, axis=1), new_preds


def benchmark_step5_oof() -> dict:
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

    # Measure unsupervised Mutual-kNN cluster ARI vs true prompt_id
    full_sim = compute_multiview_similarity_matrix(texts)
    mknn_cids = mutual_knn_agglomerative_clusters(full_sim, k=20, min_thr=0.13, max_cluster_size=18)
    mknn_ari = float(adjusted_rand_score(true_prompts, mknn_cids))

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    oof_s5 = np.empty(len(train_df), dtype=object)
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        print(f"Step 5 Fold {fold_i + 1}/5...", flush=True)
        va_texts = [texts[i] for i in va_idx]
        tr_texts = [texts[i] for i in tr_idx]
        va_sim = compute_multiview_similarity_matrix(va_texts)
        _, oof_s5[va_idx] = run_step5_pipeline(
            tr_texts,
            y_true[tr_idx],
            va_texts,
            base_probs[va_idx],
            classes,
            va_sim,
        )

    eval_s5 = evaluate_predictions(y_true, oof_s5, classes)
    summary = {
        "base_bal_acc": base_eval["balanced_accuracy"],
        "mutual_knn_cluster_ari": round(mknn_ari, 4),
        "step5_bal_acc": eval_s5["balanced_accuracy"],
        "step5_macro_f1": eval_s5["macro_f1"],
        "net_gain": round(eval_s5["balanced_accuracy"] - base_eval["balanced_accuracy"], 5),
    }
    (REPORTS_DIR / "step5_oof_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    benchmark_step5_oof()
