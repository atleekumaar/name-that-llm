"""
Unit tests for Step 5: Mutual-kNN Agglomerative Clustering & Test-Time Self-Training.
"""

import numpy as np
from src.step5_mutual_knn_selftrain import (
    mutual_knn_agglomerative_clusters,
    test_time_self_train_logprobs,
)


def test_mutual_knn_respects_max_cluster_size():
    rng = np.random.default_rng(42)
    # 25 identical/near-identical items -> must be split so max cluster size <= 18
    X = rng.normal(size=(25, 16))
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    sim = np.full((25, 25), 0.9, dtype=np.float32)
    np.fill_diagonal(sim, 1.0)

    cids = mutual_knn_agglomerative_clusters(sim, k=20, min_thr=0.1, max_cluster_size=18)
    _, counts = np.unique(cids, return_counts=True)
    assert len(cids) == 25
    assert counts.max() <= 18


def test_test_time_self_train_logprobs_shape():
    classes = ["m0", "m1", "m2"]
    tr_texts = ["alpha text one", "beta text two", "gamma text three"] * 5
    tr_y = np.array(["m0", "m1", "m2"] * 5)
    te_texts = ["alpha test sample", "beta test sample", "gamma test sample"]
    te_probs = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])

    lp = test_time_self_train_logprobs(tr_texts, tr_y, te_texts, te_probs, classes, margin_thr=0.5)
    assert lp.shape == (3, 3)
    assert np.isfinite(lp).all()
    assert np.allclose(lp.mean(axis=1), 0.0, atol=1e-6)
