"""
Unit tests for Track 2 Claude + Gemini 8-tag CLM scoring utilities.
"""

import numpy as np
import pytest
from src.cg8_clm_scoring import (
    CLAUDE_GEMINI_8,
    format_tag_prefix,
    build_masked_labels,
    extract_tag_diff_features,
)


def test_format_tag_prefix_valid_and_invalid():
    for cls in CLAUDE_GEMINI_8:
        prefix = format_tag_prefix(cls)
        assert prefix.startswith("Model: ")
        assert prefix.endswith("\n")
        assert cls in prefix

    with pytest.raises(ValueError):
        format_tag_prefix("gpt-5.5")


def test_build_masked_labels_masks_prefix_and_truncates():
    prefix = [10, 20, 30]
    response = list(range(100, 120))
    ids, labels = build_masked_labels(prefix, response, max_length=12)

    assert len(ids) == 12
    assert len(labels) == 12
    assert labels[:3] == [-100, -100, -100]
    assert labels[3:] == ids[3:]
    assert ids[:3] == prefix


def test_extract_tag_diff_features_shape_and_signal():
    rng = np.random.default_rng(42)
    lp = rng.normal(loc=-2.5, scale=0.5, size=(8, 64))
    # Make class 3 strongly preferred
    lp[3] += 1.2
    feats = extract_tag_diff_features(lp)

    assert feats.shape == (45,)
    assert np.isfinite(feats).all()
    # Win rate block starts at index 16 (after 8 mean + 8 std)
    assert feats[16 + 3] > 0.7
    # Centered mean block (0..7) should peak at index 3
    assert int(np.argmax(feats[:8])) == 3
