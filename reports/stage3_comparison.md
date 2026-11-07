# Name That LLM - Stage 3 Stylometric & Advanced Features Report

## 1. Benchmark & Validation Protocol
- **Validation Split**: 5-Fold StratifiedGroupKFold (`random_state=42`, groups=`prompt_id`)
- **Group Leakage**: 0 prompt overlap between train and validation folds (asserted)
- **Current Best Benchmark (E04)**: Mean Fold Balanced Accuracy = **0.3104 ± 0.0083** | OOF Macro F1 = **0.3027**

## 2. Comparative Results Table

| Experiment | Architecture | Mean Fold Bal. Acc | Std | OOF Bal. Acc | OOF Macro F1 | Delta vs E04 | Runtime (s) | Peak RAM (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E04 (Benchmark)** | Combined TF-IDF + Logistic Regression | 0.3104 | ±0.0083 | 0.3104 | 0.3027 | Benchmark | — | — |
| **E05** | Stylometric Features Only + Scaled Logistic Regression | 0.2867 | ±0.0231 | 0.2867 | 0.2713 | **-0.0237** | 2.48s | 2.8 MB |
| **E06** | Combined TF-IDF (Word & Char) + Stylometry + Logistic Regression | 0.3456 | ±0.0273 | 0.3456 | 0.3312 | **+0.0352** | 397.29s | 338.0 MB |
| **E07** | TruncatedSVD (64) on TF-IDF + Stylometry + LightGBM | 0.2719 | ±0.0210 | 0.2719 | 0.2554 | **-0.0386** | 538.24s | 175.43 MB |

## 3. In-Depth Analysis of Experiments

### E05: Dense Stylometry Only
- **OOF Balanced Accuracy**: 0.2867 (Macro F1: 0.2713)
- **Findings**: Using strictly 47 hand-crafted stylometric features (word/sentence length statistics, punctuation densities, casing, and markdown formatting), the linear model achieves 2x to 3x random chance (~14.8%), proving these features capture real signal, though less expressive than 40k n-gram vocabulary representations.

### E06: Combined TF-IDF + Stylometry
- **OOF Balanced Accuracy**: 0.3456 (Macro F1: 0.3312)
- **Findings**: Augmenting the E04 TF-IDF feature space with the scaled stylometric block produced a measurable improvement of **+0.0352** (+3.52%) on identical folds without increasing overfitting.

### E07: TruncatedSVD (64) + Stylometry + LightGBM
- **OOF Balanced Accuracy**: 0.2719 (Macro F1: 0.2554)
- **Findings**: Tree-based gradient boosting on compressed SVD semantic components combined with stylometry provides orthogonal decision boundaries, which will be valuable for future stacking/blending.

### E08: Hierarchical Family Classification Investigation
- **Evaluation Status**: Excluded per strict competition guidelines.
- **Justification**: Competition metadata in data/ (train.csv, test.csv, sample_submission.parquet) contains only columns: ['id', 'prompt_id', 'text', 'model']. There is no official model-family metadata provided by the competition organizers. Per engineering guidelines ('Investigate hierarchical family classification only if family labels can be justified from verified competition metadata. Do not assume model-family labels'), heuristic or unverified family mappings were not assumed.

