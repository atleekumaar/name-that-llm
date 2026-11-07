"""
Stylometric feature extraction module for Name That LLM.
Extracts rich textual, syntactical, lexical diversity, punctuation,
whitespace, and markdown formatting patterns.
"""

import re
import string
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class StylometricFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts dense stylometric and morphological features from raw text.
    Designed for zero data leakage: computes purely instance-level properties.
    """

    def __init__(self):
        self.feature_names_ = []

    def fit(self, X, y=None):
        # Instance-level extractor: no fitting necessary, but initializes feature names
        sample_feats = self._extract_text_features("Sample text.")
        self.feature_names_ = list(sample_feats.keys())
        return self

    def transform(self, X):
        if isinstance(X, pd.Series):
            texts = X.tolist()
        elif isinstance(X, pd.DataFrame):
            texts = X.iloc[:, 0].tolist()
        elif isinstance(X, np.ndarray):
            texts = X.ravel().tolist()
        else:
            texts = list(X)

        features_list = [self._extract_text_features(str(t)) for t in texts]
        feat_df = pd.DataFrame(features_list)
        if not self.feature_names_:
            self.feature_names_ = list(feat_df.columns)
        
        # Ensure no NaNs or Infs
        feat_arr = np.nan_to_num(feat_df.values, nan=0.0, posinf=0.0, neginf=0.0)
        return feat_arr

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)

    def _extract_text_features(self, text: str) -> dict:
        char_count = len(text)
        safe_char = max(1, char_count)
        
        # Word tokenization (standard alphanumeric + apostrophe)
        words = re.findall(r"\b\w+(?:'\w+)?\b", text)
        word_count = len(words)
        safe_word = max(1, word_count)

        # Sentence extraction
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        sentence_count = max(1, len(sentences))
        sentence_word_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences] or [0]
        sentence_char_lengths = [len(s) for s in sentences] or [0]

        # Sentence statistics
        mean_sent_word_len = float(np.mean(sentence_word_lengths))
        var_sent_word_len = float(np.var(sentence_word_lengths))
        mean_sent_char_len = float(np.mean(sentence_char_lengths))
        var_sent_char_len = float(np.var(sentence_char_lengths))

        # Average word length
        avg_word_length = char_count / safe_word

        # Vocabulary diversity
        lower_words = [w.lower() for w in words]
        unique_words = len(set(lower_words))
        ttr = unique_words / safe_word  # Type-Token Ratio
        
        # Hapax legomena (words occurring exactly once)
        word_freqs = pd.Series(lower_words).value_counts() if lower_words else pd.Series(dtype=int)
        hapax_count = (word_freqs == 1).sum() if not word_freqs.empty else 0
        hapax_ratio = hapax_count / safe_word

        # Punctuation frequencies
        punct_counts = {
            "comma": text.count(","),
            "period": text.count("."),
            "colon": text.count(":"),
            "semicolon": text.count(";"),
            "hyphen": text.count("-"),
            "em_dash": text.count("—") + text.count("–"),
            "exclamation": text.count("!"),
            "question": text.count("?"),
            "single_quote": text.count("'"),
            "double_quote": text.count('"'),
            "parentheses_open": text.count("("),
            "parentheses_close": text.count(")"),
            "brackets_open": text.count("[") + text.count("{"),
            "brackets_close": text.count("]") + text.count("}"),
            "ellipsis": text.count("..."),
        }
        total_punct = sum(1 for c in text if c in string.punctuation)
        punct_ratio = total_punct / safe_char

        # Case statistics
        upper_chars = sum(1 for c in text if c.isupper())
        lower_chars = sum(1 for c in text if c.islower())
        upper_ratio = upper_chars / safe_char
        lower_ratio = lower_chars / safe_char
        upper_lower_ratio = upper_chars / max(1, lower_chars)
        title_words = sum(1 for w in words if w.istitle())
        title_word_ratio = title_words / safe_word

        # Digit statistics
        digit_count = sum(1 for c in text if c.isdigit())
        digit_ratio = digit_count / safe_char
        numeric_tokens = sum(1 for w in words if w.isdigit())
        numeric_token_ratio = numeric_tokens / safe_word

        # Whitespace statistics
        space_count = text.count(" ")
        newline_count = text.count("\n")
        double_newline_count = text.count("\n\n")
        tab_count = text.count("\t")
        space_ratio = space_count / safe_char
        newline_ratio = newline_count / safe_char
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        avg_paragraph_len = char_count / max(1, len(paragraphs))

        # Markdown formatting patterns
        md_bullet_stars = len(re.findall(r"(?:^|\n)\s*\*\s+", text))
        md_bullet_hyphens = len(re.findall(r"(?:^|\n)\s*-\s+", text))
        md_bullet_plus = len(re.findall(r"(?:^|\n)\s*\+\s+", text))
        md_numbered_lists = len(re.findall(r"(?:^|\n)\s*\d+\.\s+", text))
        md_bold = len(re.findall(r"\*\*[^*]+\*\*|__[^_]+__", text))
        md_italic = len(re.findall(r"\*[^*]+\*|_[^_]+_", text))
        md_code_inline = len(re.findall(r"`[^`\n]+`", text))
        md_code_block = len(re.findall(r"```", text))
        md_headers = len(re.findall(r"(?:^|\n)#{1,6}\s+", text))
        md_quotes = len(re.findall(r"(?:^|\n)>\s+", text))
        md_horizontal_rules = len(re.findall(r"(?:^|\n)(?:---|\*\*\*|___)\s*(?:\n|$)", text))

        features = {
            # Basic counts
            "char_count": float(char_count),
            "word_count": float(word_count),
            "sentence_count": float(sentence_count),
            "mean_sent_word_len": mean_sent_word_len,
            "var_sent_word_len": var_sent_word_len,
            "mean_sent_char_len": mean_sent_char_len,
            "var_sent_char_len": var_sent_char_len,
            "avg_word_length": avg_word_length,
            # Lexical diversity
            "ttr": ttr,
            "hapax_ratio": hapax_ratio,
            # Punctuation
            "total_punct": float(total_punct),
            "punct_ratio": punct_ratio,
            "comma_ratio": punct_counts["comma"] / safe_char,
            "period_ratio": punct_counts["period"] / safe_char,
            "colon_ratio": punct_counts["colon"] / safe_char,
            "semicolon_ratio": punct_counts["semicolon"] / safe_char,
            "hyphen_ratio": punct_counts["hyphen"] / safe_char,
            "em_dash_ratio": punct_counts["em_dash"] / safe_char,
            "exclamation_ratio": punct_counts["exclamation"] / safe_char,
            "question_ratio": punct_counts["question"] / safe_char,
            "single_quote_ratio": punct_counts["single_quote"] / safe_char,
            "double_quote_ratio": punct_counts["double_quote"] / safe_char,
            "parentheses_ratio": (punct_counts["parentheses_open"] + punct_counts["parentheses_close"]) / safe_char,
            "brackets_ratio": (punct_counts["brackets_open"] + punct_counts["brackets_close"]) / safe_char,
            "ellipsis_ratio": punct_counts["ellipsis"] / safe_char,
            # Casing
            "upper_ratio": upper_ratio,
            "lower_ratio": lower_ratio,
            "upper_lower_ratio": upper_lower_ratio,
            "title_word_ratio": title_word_ratio,
            # Digits
            "digit_ratio": digit_ratio,
            "numeric_token_ratio": numeric_token_ratio,
            # Whitespace
            "space_ratio": space_ratio,
            "newline_ratio": newline_ratio,
            "double_newline_count": float(double_newline_count),
            "tab_count": float(tab_count),
            "avg_paragraph_len": avg_paragraph_len,
            # Markdown patterns
            "md_bullet_stars": float(md_bullet_stars),
            "md_bullet_hyphens": float(md_bullet_hyphens),
            "md_bullet_plus": float(md_bullet_plus),
            "md_numbered_lists": float(md_numbered_lists),
            "md_bold": float(md_bold),
            "md_italic": float(md_italic),
            "md_code_inline": float(md_code_inline),
            "md_code_block": float(md_code_block),
            "md_headers": float(md_headers),
            "md_quotes": float(md_quotes),
            "md_horizontal_rules": float(md_horizontal_rules),
        }

        return features

