"""
Feature extraction module for Name That LLM.
Constructs leak-free text feature extractors including word-level,
character-level, and combined n-gram TF-IDF representations.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def get_word_vectorizer(
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 15000,
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Build word-level TF-IDF vectorizer."""
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w+\b",
    )


def get_char_vectorizer(
    ngram_range: tuple[int, int] = (3, 5),
    max_features: int = 25000,
    min_df: int = 3,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Build character n-gram TF-IDF vectorizer (captures sub-word morphology and punctuation patterns)."""
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
    )


def get_combined_vectorizer(
    word_ngram_range: tuple[int, int] = (1, 2),
    word_max_features: int = 15000,
    char_ngram_range: tuple[int, int] = (3, 5),
    char_max_features: int = 25000,
) -> FeatureUnion:
    """Build combined word and character n-gram FeatureUnion."""
    word_vec = get_word_vectorizer(ngram_range=word_ngram_range, max_features=word_max_features)
    char_vec = get_char_vectorizer(ngram_range=char_ngram_range, max_features=char_max_features)
    return FeatureUnion([
        ("word_tfidf", word_vec),
        ("char_tfidf", char_vec),
    ])

