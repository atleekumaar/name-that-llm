"""
Track 2: Claude + Gemini 8-Tag Class-Tagged Causal LM (CLM) scoring utilities.
Shared between local unit tests, Kaggle GPU training notebook, and future inference plugin.

Follows the class-tagged LM convention ("Model: <class>\n") where cross-entropy
loss and per-token log-probabilities are computed strictly on response tokens
(tag prefix tokens are masked with -100).
"""

from typing import Sequence
import numpy as np

CLAUDE_GEMINI_8 = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]


def format_tag_prefix(model_name: str) -> str:
    """Format the class-conditioning prefix for a candidate LLM author."""
    if model_name not in CLAUDE_GEMINI_8:
        raise ValueError(f"Unknown Claude/Gemini-8 class: {model_name}")
    return f"Model: {model_name}\n"


def build_masked_labels(
    prefix_ids: Sequence[int],
    response_ids: Sequence[int],
    max_length: int = 320,
) -> tuple[list[int], list[int]]:
    """
    Concatenate prefix_ids + response_ids truncated to max_length, and build
    labels masked with -100 over all prefix positions so loss only trains on
    generating the author's response tokens.
    """
    p_len = len(prefix_ids)
    max_resp = max(1, max_length - p_len)
    resp = list(response_ids)[:max_resp]
    input_ids = list(prefix_ids) + resp
    labels = [-100] * p_len + resp
    return input_ids, labels


def extract_tag_diff_features(lp_matrix: np.ndarray) -> np.ndarray:
    """
    Given per-token log-probabilities under all K=8 class tags with shape (K, T),
    extract a fixed-size discriminative feature vector:
      - Per-tag mean log-prob (centered across tags): K features
      - Per-tag std of centered log-prob across tokens: K features
      - Per-tag positive-token win rate (fraction of tokens where tag is best): K features
      - Per-tag log-prob skewness proxy (q75 - q25) of centered log-prob: K features
      - Top within-family pairwise mean log-prob gaps (Claude pairs + Gemini pairs): 13 features
    Total = 4*K + 13 = 45 features for K=8.
    """
    lp = np.asarray(lp_matrix, dtype=np.float64)
    if lp.ndim != 2 or lp.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty array (K, T), got shape {lp.shape}")
    K, _ = lp.shape
    centered = lp - lp.mean(axis=0, keepdims=True)

    mean_c = centered.mean(axis=1)
    std_c = centered.std(axis=1)
    win_rate = (np.argmax(lp, axis=0)[None, :] == np.arange(K)[:, None]).mean(axis=1)
    iqr_c = np.percentile(centered, 75, axis=1) - np.percentile(centered, 25, axis=1)

    # All intra-family pairwise gaps for Claude (indices 0..4 -> 10 pairs) and Gemini (5..7 -> 3 pairs)
    pair_gaps = []
    for i in range(5):
        for j in range(i + 1, 5):
            if j < K:
                pair_gaps.append(mean_c[i] - mean_c[j])
    for i in range(5, 8):
        for j in range(i + 1, 8):
            if j < K:
                pair_gaps.append(mean_c[i] - mean_c[j])

    feats = np.concatenate([mean_c, std_c, win_rate, iqr_c, np.asarray(pair_gaps, dtype=np.float64)])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
