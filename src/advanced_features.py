"""
Advanced feature pipelines for Name That LLM.
Combines TF-IDF n-grams with stylometric features, supports SVD dimensionality
reduction, and guarantees strict train-only fitting without leakage.
"""

from typing import Optional
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from src.features import get_combined_vectorizer
from src.stylometric_features import StylometricFeatureExtractor


class ScaledStylometryTransformer(BaseEstimator, TransformerMixin):
    """Extracts stylometric features and standardizes them with StandardScaler."""

    def __init__(self, with_mean: bool = True):
        self.with_mean = with_mean
        self.extractor = StylometricFeatureExtractor()
        self.scaler = StandardScaler(with_mean=self.with_mean)

    def fit(self, X, y=None):
        X_sty = self.extractor.fit_transform(X)
        self.scaler.fit(X_sty)
        return self

    def transform(self, X):
        X_sty = self.extractor.transform(X)
        return self.scaler.transform(X_sty)


class CombinedTfidfStylometryTransformer(BaseEstimator, TransformerMixin):
    """
    Leak-free transformer that combines:
    1. Word (1-2) and Char (3-5) TF-IDF (sparse)
    2. Scaled stylometric features (converted to CSR sparse)
    """

    def __init__(
        self,
        word_ngram_range=(1, 2),
        word_max_features=15000,
        char_ngram_range=(3, 5),
        char_max_features=25000,
    ):
        self.word_ngram_range = word_ngram_range
        self.word_max_features = word_max_features
        self.char_ngram_range = char_ngram_range
        self.char_max_features = char_max_features
        self.tfidf_union = None
        self.stylometry_scaler = None

    def fit(self, X, y=None):
        self.tfidf_union = get_combined_vectorizer(
            word_ngram_range=self.word_ngram_range,
            word_max_features=self.word_max_features,
            char_ngram_range=self.char_ngram_range,
            char_max_features=self.char_max_features,
        )
        self.tfidf_union.fit(X)

        self.stylometry_scaler = ScaledStylometryTransformer(with_mean=True)
        self.stylometry_scaler.fit(X)
        return self

    def transform(self, X):
        X_tfidf = self.tfidf_union.transform(X)
        X_sty_dense = self.stylometry_scaler.transform(X)
        X_sty_sparse = sparse.csr_matrix(X_sty_dense)
        return sparse.hstack([X_tfidf, X_sty_sparse]).tocsr()


class TfidfSvdStylometryTransformer(BaseEstimator, TransformerMixin):
    """
    Transforms text into dense features for tree-based models:
    1. TF-IDF + TruncatedSVD(n_components=128)
    2. Scaled stylometric features
    Concatenates into dense float32 numpy array.
    """

    def __init__(
        self,
        n_components: int = 128,
        random_state: int = 42,
        word_max_features: int = 10000,
        char_max_features: int = 15000,
    ):
        self.n_components = n_components
        self.random_state = random_state
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.tfidf_union = None
        self.svd = None
        self.stylometry_scaler = None

    def fit(self, X, y=None):
        self.tfidf_union = get_combined_vectorizer(
            word_max_features=self.word_max_features,
            char_max_features=self.char_max_features,
        )
        X_tfidf = self.tfidf_union.fit_transform(X)

        self.svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        self.svd.fit(X_tfidf)

        self.stylometry_scaler = ScaledStylometryTransformer(with_mean=True)
        self.stylometry_scaler.fit(X)
        return self

    def transform(self, X):
        X_tfidf = self.tfidf_union.transform(X)
        X_svd = self.svd.transform(X_tfidf)
        X_sty = self.stylometry_scaler.transform(X)
        return np.hstack([X_svd, X_sty]).astype(np.float32)

