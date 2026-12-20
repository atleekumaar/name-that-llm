"""
Unit tests for Step 4 Multi-Threshold Cluster Consensus & Small-Cluster Sinkhorn.
"""

import numpy as np
from src.step4_consensus_cluster import (
    compute_multiview_similarity_matrix,
    upper_bounded_cluster_sinkhorn,
    consensus_cluster_hungarian,
)


def test_upper_bounded_sinkhorn_caps_column_sums():
    rng = np.random.default_rng(11)
    P = rng.dirichlet(np.ones(18), size=5)
    P[:, 0] += 5.0
    P /= P.sum(axis=1, keepdims=True)
    cids = np.zeros(5, dtype=np.int32)

    out = upper_bounded_cluster_sinkhorn(P, cids, min_size=2, max_size=13, damping=1.0, n_iters=20)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    assert out[:, 0].sum() <= 1.05


def test_consensus_cluster_hungarian_valid_output():
    texts = [
        "Explain neural network backpropagation using the chain rule step by step.",
        "Explain how backpropagation works in neural networks using the chain rule.",
        "Write a SQL query to find the second highest salary in an employee table.",
    ] * 6
    sim = compute_multiview_similarity_matrix(texts)
    classes = [f"m{i}" for i in range(18)]
    rng = np.random.default_rng(7)
    probs = rng.dirichlet(np.ones(18), size=len(texts))
    cur_preds = np.asarray(classes)[probs.argmax(axis=1)]

    new_preds = consensus_cluster_hungarian(
        probs,
        cur_preds,
        classes,
        sim,
        thresholds=(0.10, 0.14),
        lo=2,
        hi=18,
        max_changed_share=1.0,
    )
    assert len(new_preds) == len(texts)
    assert all(p in classes for p in new_preds)
