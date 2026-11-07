# Name That LLM - Exploratory Data Analysis Report

## 1. Executive Summary
- **Total Training Samples**: 2699
- **Total Test Samples**: 3
- **Total Target Classes**: 18
- **Unique Prompts (`prompt_id`)**: 150
- **Prompts with all 18 models present**: 149
- **Prompts with 17 models present**: 1 (Missing model: [('p002', ['claude-fable-5'])])
- **Exact Duplicate Texts in Train**: 0
- **Exact Train-Test Text Overlap**: 0

## 2. Text Length and Complexity Statistics

Overall training text metrics:

|                 |   count |        mean |          std |          min |         25% |         50% |          75% |        max |
|:----------------|--------:|------------:|-------------:|-------------:|------------:|------------:|-------------:|-----------:|
| char_count      |    2699 | 755.289     | 377.371      | 230          | 429         | 670         | 1027         | 1900       |
| word_count      |    2699 | 114.66      |  58.2814     |  36          |  64         | 101         |  157         |  274       |
| avg_word_length |    2699 |   6.64656   |   0.54785    |   5.28125    |   6.26005   |   6.60331   |    7         |    8.90697 |
| sentence_count  |    2699 |   4.87551   |   2.1761     |   1          |   3         |   5         |    6         |   14       |
| punct_ratio     |    2699 |   0.0242896 |   0.00621497 |   0.00180505 |   0.0200655 |   0.0236486 |    0.0276853 |    0.10628 |

## 3. Class-Level Stylometric Profiles

Per-class aggregated text characteristics:

| model                  |   sample_count |   mean_char_count |   std_char_count |   median_char_count |   min_char_count |   max_char_count |   mean_word_count |   std_word_count |   median_word_count |   mean_avg_word_length |   mean_punct_ratio |   mean_sentence_count |
|:-----------------------|---------------:|------------------:|-----------------:|--------------------:|-----------------:|-----------------:|------------------:|-----------------:|--------------------:|-----------------------:|-------------------:|----------------------:|
| claude-opus-4-8        |            150 |           809.807 |          388.628 |               731.5 |              277 |             1657 |           123.593 |          61.6063 |               109   |                6.6346  |          0.0249115 |               5.1     |
| claude-opus-5          |            150 |           762.813 |          377.215 |               725.5 |              250 |             1581 |           123.44  |          62.2855 |               116.5 |                6.24534 |          0.0264104 |               5.24    |
| claude-sonnet-5        |            150 |           816.58  |          430.811 |               707   |              248 |             1830 |           120.047 |          64.2763 |                99.5 |                6.87631 |          0.0256314 |               4.59333 |
| gemini-3.1-pro-preview |            150 |           782.967 |          379.29  |               714   |              267 |             1681 |           119.347 |          59.5866 |               104   |                6.62402 |          0.0202196 |               5.78    |
| glm-5.3-flash          |            150 |           777.6   |          370.466 |               744   |              240 |             1702 |           119.167 |          58.2167 |               112   |                6.58894 |          0.0257892 |               5.4     |
| gpt-5.6-sol            |            150 |           779.353 |          390.35  |               747.5 |              254 |             1714 |           118.927 |          60.4923 |               111.5 |                6.60513 |          0.0250346 |               4.98    |
| gpt-6-astra            |            150 |           750.253 |          372.479 |               677.5 |              245 |             1659 |           117.773 |          59.1397 |               105.5 |                6.40481 |          0.0230468 |               5.57333 |
| gemini-3.7-flash       |            150 |           828.687 |          431.506 |               717.5 |              265 |             1900 |           117.107 |          59.788  |               101.5 |                7.06734 |          0.0192419 |               4.81333 |
| gpt-5.6-luna           |            150 |           766.633 |          377.233 |               673   |              270 |             1686 |           115.393 |          57.7619 |               104.5 |                6.70778 |          0.0259654 |               4.93333 |
| claude-opus-4-6        |            150 |           771.207 |          387.14  |               687.5 |              287 |             1766 |           115.147 |          60.8739 |                98.5 |                6.78664 |          0.0212503 |               4.33333 |
| gpt-5.6-terra          |            150 |           746.58  |          363     |               648.5 |              272 |             1724 |           113.26  |          54.4564 |               100.5 |                6.59868 |          0.0260111 |               4.46667 |
| claude-fable-5         |            149 |           731.02  |          371.8   |               646   |              259 |             1875 |           112.497 |          58.1784 |               100   |                6.56807 |          0.0256017 |               4.74497 |
| gemini-3.6-flash       |            150 |           758.56  |          370.915 |               634.5 |              281 |             1729 |           111.153 |          54.141  |                95.5 |                6.84123 |          0.0200296 |               4.6     |
| glm-5.3                |            150 |           710.273 |          344.969 |               616.5 |              258 |             1587 |           110.34  |          56.8117 |                96   |                6.56086 |          0.0260513 |               4.91333 |
| gpt-5.5                |            150 |           698.647 |          343.157 |               643.5 |              230 |             1516 |           110.273 |          54.6821 |               103.5 |                6.37025 |          0.0279525 |               4.38    |
| qwen3.8-max            |            150 |           707.733 |          355.828 |               625   |              253 |             1742 |           108.347 |          56.7819 |                98.5 |                6.6221  |          0.0273307 |               4.97333 |
| kimi-k3                |            150 |           690.133 |          329.029 |               594.5 |              250 |             1503 |           107.367 |          53.7132 |                89   |                6.50849 |          0.0266204 |               4.5     |
| gemini-3.8-flash       |            150 |           706.2   |          376.034 |               583   |              274 |             1826 |           100.68  |          52.8035 |                84   |                7.0269  |          0.0201237 |               4.43333 |

## 4. Key Stylistic Distinctions Between Models
- **Longest Output Model**: `claude-opus-4-8` (Mean 123.6 words, 809.8 chars)
- **Shortest Output Model**: `gemini-3.8-flash` (Mean 100.7 words, 706.2 chars)
- **Highest Punctuation Density**: `gpt-5.5` (2.80%)
- **Lowest Punctuation Density**: `gemini-3.7-flash` (1.92%)

## 5. Data Leakage Assessment & Validation Strategy
1. **Prompt Confounding**: All 18 models respond to identical underlying prompts. Random row-level K-Fold splitting would result in the exact same prompt appearing in both train and validation sets, allowing the model to memorize prompt topics rather than LLM authorship stylometry.
2. **Required Validation Scheme**: 5-Fold `StratifiedGroupKFold` grouped on `prompt_id`. This strictly isolates unseen prompts in the validation fold, exactly reflecting test evaluation.
3. **Preprocessing Leakage**: Vectorizer tokenizers and vocabulary must be fit strictly on training fold splits and never on the validation folds or test set.

## 6. Generated Visualizations
- `reports/eda_word_length_distribution.png`
- `reports/eda_character_and_punctuation.png`
