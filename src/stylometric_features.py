"""
Stylometric feature extraction module for Name That LLM.
Extracts rich textual, syntactical, lexical diversity, punctuation,
whitespace, and markdown formatting patterns.
"""

import re
import string
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class StylometricFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts dense stylometric and morphological features from raw text.
    Designed for zero data leakage: computes purely instance-level properties.
    """

    def __init__(self, include_typographic_invariants: bool = False):
        self.include_typographic_invariants = include_typographic_invariants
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
        word_freqs = Counter(lower_words)
        hapax_count = sum(1 for c in word_freqs.values() if c == 1)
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

        if self.include_typographic_invariants:
            curly_single = text.count("\u2019") + text.count("\u2018")
            curly_double = text.count("\u201c") + text.count("\u201d")
            straight_single = punct_counts["single_quote"]
            straight_double = punct_counts["double_quote"]
            em_dash_only = text.count("\u2014")
            en_dash_only = text.count("\u2013")
            double_hyphen = text.count("--")
            unicode_ellipsis = text.count("\u2026")
            per_100w = 100.0 / safe_word

            total_curly = curly_single + curly_double
            total_straight = straight_single + straight_double

            features.update({
                # Curly vs straight typographic habits (per 100 words + ratios)
                "curly_single_per100w": curly_single * per_100w,
                "curly_double_per100w": curly_double * per_100w,
                "straight_single_per100w": straight_single * per_100w,
                "straight_double_per100w": straight_double * per_100w,
                "curly_vs_straight_ratio": total_curly / max(1, total_curly + total_straight),
                # Dash & ellipsis separation
                "em_dash_only_per100w": em_dash_only * per_100w,
                "en_dash_only_per100w": en_dash_only * per_100w,
                "double_hyphen_per100w": double_hyphen * per_100w,
                "unicode_ellipsis_per100w": unicode_ellipsis * per_100w,
                # Length-invariant per-100-words markdown rates
                "md_bold_per100w": md_bold * per_100w,
                "md_italic_per100w": md_italic * per_100w,
                "md_headers_per100w": md_headers * per_100w,
                "md_bullet_hyphens_per100w": md_bullet_hyphens * per_100w,
                "md_bullet_stars_per100w": md_bullet_stars * per_100w,
                "md_numbered_per100w": md_numbered_lists * per_100w,
                "md_code_inline_per100w": md_code_inline * per_100w,
                "double_newline_per100w": double_newline_count * per_100w,
                # Binary typographic invariant flags
                "has_em_dash": float(em_dash_only > 0),
                "has_curly_single": float(curly_single > 0),
                "has_curly_double": float(curly_double > 0),
                "has_straight_quotes": float(total_straight > 0),
                "has_unicode_ellipsis": float(unicode_ellipsis > 0),
            })

        return features

