"""
Unit tests for Phase 4 V3 Masked-Locked Sinkhorn & Multi-Scale Soft-Hungarian.
"""

import numpy as np
from src.phase4_clean_v3 import apply_masked_sinkhorn_and_hungarian, LOCKED_CLASSES


def test_locked_classes_are_never_modified():
    classes = sorted([
        "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
        "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
        "gpt-6-astra", "kimi-k3", "qwen3.8-max",
    ])
    rng = np.random.default_rng(42)
    probs = rng.dirichlet(np.ones(18), size=30)
    cur_preds = np.asarray(classes)[probs.argmax(axis=1)]
    # Force first 6 rows to be locked classes
    locked_list = sorted(LOCKED_CLASSES)
    for i, c in enumerate(locked_list):
        cur_preds[i] = c

    tight = np.array([i % 5 for i in range(30)])
    broad = np.array([i % 3 for i in range(30)])

    P_out, new_preds = apply_masked_sinkhorn_and_hungarian(probs, cur_preds, classes, tight, broad)
    assert P_out.shape == probs.shape
    assert np.isfinite(P_out).all()
    for i, c in enumerate(locked_list):
        assert new_preds[i] == c
    # Unlocked rows must never be reassigned into locked classes
    for i in range(6, 30):
        if cur_preds[i] not in LOCKED_CLASSES:
            assert new_preds[i] not in LOCKED_CLASSES
