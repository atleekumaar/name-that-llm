"""
Automated unit tests for stylometric and advanced feature extraction.
"""

import numpy as np
import pytest
from src.stylometric_features import StylometricFeatureExtractor
from src.advanced_features import (
    ScaledStylometryTransformer,
    CombinedTfidfStylometryTransformer,
    TfidfSvdStylometryTransformer,
)


def test_stylometric_feature_extractor_basic():
    texts = [
        "This is a standard sentence. Here is another one!",
        "Check **markdown** bold, `code`, and # Header!\n\nNew paragraph with 123 digits.",
        "",  # Edge case: empty string
        "     \n\n\t  ",  # Edge case: whitespace only
    ]
    extractor = StylometricFeatureExtractor()
    features = extractor.fit_transform(texts)
    
    # Check dimensions
    assert features.shape[0] == len(texts)
    assert features.shape[1] > 30
    
    # Check that there are no NaNs or Infs
    assert not np.isnan(features).any(), "NaN values detected in stylometric features"
    assert not np.isinf(features).any(), "Inf values detected in stylometric features"

    # Feature names check
    names = extractor.get_feature_names_out()
    assert len(names) == features.shape[1]
    assert "char_count" in names
    assert "ttr" in names
    assert "md_bold" in names
    assert "md_code_inline" in names


def test_scaled_stylometry_transformer():
    texts = [
        "Alpha beta gamma delta. Quick brown fox.",
        "A second document with more words and interesting patterns.",
        "Third document with punctuation: dashes—and quotes!",
    ]
    transformer = ScaledStylometryTransformer()
    res = transformer.fit_transform(texts)
    assert res.shape[0] == 3
    assert not np.isnan(res).any()


def test_combined_tfidf_stylometry_transformer():
    texts = [
        "First document with enough text to generate ngrams for both word and character levels.",
        "Second document containing distinct stylometry, words, and phrasing.",
        "Third document with different vocabulary and structure altogether.",
    ]
    transformer = CombinedTfidfStylometryTransformer(
        word_max_features=50,
        char_max_features=50,
    )
    res = transformer.fit_transform(texts)
    assert res.shape[0] == len(texts)
    assert res.shape[1] > 50  # Must include TF-IDF + stylometric features
    assert hasattr(res, "tocsr")  # Sparse matrix
    assert not np.isnan(res.data).any()


def test_tfidf_svd_stylometry_transformer():
    texts = [
        "First document for svd test with enough content.",
        "Second document for svd test with different content.",
        "Third document for svd test with unique punctuation!",
    ]
    transformer = TfidfSvdStylometryTransformer(
        n_components=2,
        word_max_features=50,
        char_max_features=50,
    )
    res = transformer.fit_transform(texts)
    assert isinstance(res, np.ndarray)
    assert res.shape[0] == len(texts)
    assert res.shape[1] == 2 + len(StylometricFeatureExtractor().fit(texts).feature_names_)
    assert not np.isnan(res).any()


def test_typographic_invariants_extractor():
    texts = [
        "Here’s a “curly” quote example—with an em dash and… ellipsis.",
        "Here's a \"straight\" quote example -- with double hyphen.",
    ]
    base_ext = StylometricFeatureExtractor(include_typographic_invariants=False)
    typo_ext = StylometricFeatureExtractor(include_typographic_invariants=True)

    base_feats = base_ext.fit_transform(texts)
    typo_feats = typo_ext.fit_transform(texts)

    assert base_feats.shape[1] == 47
    assert typo_feats.shape[1] > 47
    names = typo_ext.get_feature_names_out().tolist()
    assert typo_feats[0, names.index("has_em_dash")] == 1.0
    assert typo_feats[0, names.index("has_curly_single")] == 1.0
    assert typo_feats[0, names.index("has_curly_double")] == 1.0
    assert typo_feats[1, names.index("has_straight_quotes")] == 1.0
    assert typo_feats[1, names.index("has_em_dash")] == 0.0


