"""
Unit tests for Phase 1 post-processing & calibration suite.
"""

import numpy as np
from src.phase1_postprocess import (
    sinkhorn_calibrate,
    discover_prompt_clusters,
    prompt_cluster_hungarian,
    UpgradedSiblingResidual,
)


def test_sinkhorn_calibrate_balances_marginals():
    rng = np.random.default_rng(42)
    raw = rng.dirichlet(np.linspace(0.5, 4.0, 18), size=180)
    cal = sinkhorn_calibrate(raw, temperature=1.0, damping=1.0, n_iters=25)

    assert cal.shape == raw.shape
    assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(cal >= 0.0)
    # Column marginals should be much closer to uniform 180/18 = 10.0
    raw_col_std = raw.sum(axis=0).std()
    cal_col_std = cal.sum(axis=0).std()
    assert cal_col_std < raw_col_std


def test_prompt_cluster_hungarian_valid_probs():
    texts = [
        "Explain quantum entanglement simply for a high school student using an analogy.",
        "Explain quantum entanglement simply for a high school student with an analogy.",
        "Write a Python function to reverse a binary tree iteratively using a stack.",
    ]
    clusters = discover_prompt_clusters(texts, sim_threshold=0.25)
    assert len(clusters) == 3
    assert clusters[0] == clusters[1]

    rng = np.random.default_rng(7)
    probs = rng.dirichlet(np.ones(18), size=3)
    out = prompt_cluster_hungarian(probs, clusters, alpha=0.3, margin_gate=0.5)
    assert out.shape == probs.shape
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    assert not np.isnan(out).any()


def test_upgraded_sibling_residual_preserves_simplex():
    labels = [
        "claude-fable-5", "claude-opus-4-6", "claude-opus-5",
        "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol",
        "gemini-3.6-flash", "gemini-3.7-flash",
        "glm-5.3", "glm-5.3-flash",
    ]
    texts = [
        "## Overview\n\n- Point one\n- Point two\n\nIn summary, here's the answer.",
        "### Details\n\n* First item\n* Second item\n\nCertainly! $$E=mc^2$$",
        "1. Step one\n2. Step two\n\n```python\nprint(1)\n```",
    ] * 10
    y = np.array([labels[i % len(labels)] for i in range(len(texts))])

    res = UpgradedSiblingResidual(labels, strength=0.15).fit(texts, y)
    base_probs = np.full((len(texts), len(labels)), 1.0 / len(labels))
    out = res.predict_probs(base_probs, texts)

    assert out.shape == base_probs.shape
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(out >= 0.0)
    assert not np.isnan(out).any()
