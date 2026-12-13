"""
Unit tests for Phase 3 burstiness, MATTR, contraction, and sibling log-odds features.
"""

import numpy as np
from src.phase3_ensemble import (
    extract_burstiness_and_contraction_features,
    compute_sibling_log_odds_features,
)


def test_burstiness_and_contraction_features():
    texts = [
        "It's clear we can't ignore this. Here's why! Short sentence. Another very long and detailed sentence explaining everything.",
        "It is clear that we cannot ignore this. Therefore, we must examine the evidence carefully.\n\nIn summary, the conclusion holds.",
    ]
    X = extract_burstiness_and_contraction_features(texts)
    assert X.shape == (2, 11)
    assert np.isfinite(X).all()
    # First text uses contractions, second uses formal expansions
    assert X[0, 3] > X[1, 3]


def test_compute_sibling_log_odds_features():
    classes = [
        "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
        "claude-opus-5", "claude-sonnet-5",
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
        "glm-5.3", "glm-5.3-flash",
        "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
        "gpt-6-astra", "kimi-k3", "qwen3.8-max",
    ]
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(18), size=5)
    X = compute_sibling_log_odds_features([p], classes)
    assert X.shape == (5, 7)
    assert np.isfinite(X).all()
