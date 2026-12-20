"""
Unit tests for Step 1 & Step 2 multi-view clustering and guarded Hungarian assignment.
"""

import numpy as np
from src.step2_cluster_upgrade import (
    build_multiview_similarity_clusters,
    guarded_cluster_hungarian,
)


def test_multiview_clustering_and_guarded_hungarian():
    texts = [
        "Explain how photosynthesis converts sunlight into chemical energy in plant chloroplasts.",
        "Explain how photosynthesis turns sunlight into chemical energy inside plant chloroplasts.",
        "Write a binary search algorithm in Python with O(log n) time complexity.",
    ] * 6
    cids, mean_sim = build_multiview_similarity_clusters(texts, thr=0.10, lo=2, hi=18, use_svd=False)
    assert len(cids) == len(texts)
    assert mean_sim >= 0.0

    classes = [f"m{i}" for i in range(18)]
    rng = np.random.default_rng(42)
    probs = rng.dirichlet(np.ones(18), size=len(texts))
    cur_preds = np.asarray(classes)[probs.argmax(axis=1)]
    new_preds = guarded_cluster_hungarian(probs, cur_preds, classes, cids, lo=2, hi=18, max_changed_share=1.0)
    assert len(new_preds) == len(texts)
    assert all(p in classes for p in new_preds)
