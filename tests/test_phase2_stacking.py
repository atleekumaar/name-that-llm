"""
Unit tests for Phase 2 meta-feature construction and stacking pipeline.
"""

import numpy as np
from src.phase2_stacking import probs_to_meta_features


def test_probs_to_meta_features_shape_and_finite():
    rng = np.random.default_rng(123)
    p1 = rng.dirichlet(np.ones(18), size=12)
    p2 = rng.dirichlet(np.ones(18), size=12)
    clusters = np.array([0, 0, 0, 1, 1, 2, 3, 4, 5, 5, 6, 7])

    X = probs_to_meta_features([p1, p2], clusters)
    # Per model: 18 (log_p) + 18 (centered) + 3 (margin, max_p, entropy) = 39 cols
    assert X.shape == (12, 78)
    assert np.isfinite(X).all()
