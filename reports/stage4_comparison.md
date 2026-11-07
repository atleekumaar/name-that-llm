# Name That LLM - Stage 4 Optimization, Ablation & Ensembling Report

## 1. Executive Summary & New Benchmarks

- **Validation Protocol**: 5-Fold StratifiedGroupKFold (`random_state=42`, groups=`prompt_id`).
- **Hyperparameter Selection Protocol**: Leave-One-Fold-Out Selection Protocol. For each outer validation fold $k$, candidate parameters are evaluated strictly on the remaining 4 training folds ($\{j \neq k\}$). Fold $k$ validation data is never used to pick parameters, ensuring zero optimistic selection bias.
- **Ensemble Weight Optimization**: Blending weights $w^*$ are fit strictly on out-of-fold predictions from the other 4 folds. Zero ground-truth leakage into validation folds.

### Benchmark Progression

| Stage | Architecture / Model | Mean Fold Bal. Acc | Std | Overall OOF Bal. Acc | OOF Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Initial Baseline | E04 (Word+Char TF-IDF + LogReg) | 0.3104 | ±0.0083 | 0.3104 | 0.3027 |
| Stage 3 Best | E06 (TF-IDF + Scaled Stylometry) | 0.3456 | ±0.0273 | 0.3456 | 0.3312 |
| Stage 4 Tuned | E09 (Logistic Regression C Tuning (Leave-One-Fold-Out Protocol)) | 0.3545 | ±0.0287 | 0.3545 | 0.3418 |
| Stage 4 Tuned | E10 (TF-IDF Architecture Tuning (Leave-One-Fold-Out Protocol)) | 0.3604 | ±0.0217 | 0.3604 | 0.3482 |
| Stage 4 Tuned | E11 (Stylometric Scaling Strategy & Weight Optimization) | 0.3648 | ±0.0240 | 0.3649 | 0.3494 |
| Stage 4 Ensemble | Ens1_E04_E06 | 0.3796 | ±0.0175 | 0.3797 | 0.3655 |
| Stage 4 Ensemble | Ens2_E02_E06 | 0.3770 | ±0.0190 | 0.3771 | 0.3623 |
| Stage 4 Ensemble | Ens3_E07_E06 | 0.3474 | ±0.0266 | 0.3474 | 0.3317 |

## 2. Task 1: Hyperparameter Optimization Breakdown

### E09: Regularization C Optimization
- Selected $C^*$ per outer fold: `[8.0, 8.0, 8.0, 4.0, 8.0]`
- Mean Fold Balanced Accuracy: **0.3545 ± 0.0287**
- Overall OOF Macro F1: **0.3418**

### E10: TF-IDF Representation Architecture Tuning
- Selected configurations per fold: `['cfg_char_heavy', 'cfg_char_heavy', 'cfg_char_heavy', 'cfg_char_heavy', 'cfg_char_heavy']`
- Mean Fold Balanced Accuracy: **0.3604 ± 0.0217**
- Overall OOF Macro F1: **0.3482**

### E11: Stylometric Feature Scaling & Weighting
- Selected scaling strategies per fold: `['minmax_x1.0', 'minmax_x1.0', 'minmax_x1.0', 'minmax_x1.0', 'minmax_x1.0']`
- Mean Fold Balanced Accuracy: **0.3648 ± 0.0240**
- Overall OOF Macro F1: **0.3494**

## 3. Task 2: Systematic Feature Ablation Matrix

| Ablation Code | Modalities Included | Mean Fold Bal. Acc | Std | Overall OOF Bal. Acc | OOF Macro F1 | Runtime (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `A01_Word_Only` | Word TF-IDF (1-2) Only | 0.2819 | ±0.0151 | 0.2819 | 0.2687 | 19.2s |
| `A02_Char_Only` | Char TF-IDF (3-5) Only | 0.3111 | ±0.0056 | 0.3112 | 0.3004 | 117.35s |
| `A03_Sty_Only` | Stylometry (47 metrics) Only | 0.2882 | ±0.0254 | 0.2882 | 0.2735 | 3.22s |
| `A04_Word_Char` | Word + Char TF-IDF (E04 baseline) | 0.3104 | ±0.0083 | 0.3104 | 0.3027 | 89.3s |
| `A05_Word_Sty` | Word TF-IDF + Stylometry | 0.3245 | ±0.0292 | 0.3245 | 0.3084 | 75.21s |
| `A06_Char_Sty` | Char TF-IDF + Stylometry | 0.3337 | ±0.0273 | 0.3337 | 0.3192 | 329.53s |
| `A07_All_Features` | Word + Char + Stylometry (E06 architecture) | 0.3456 | ±0.0273 | 0.3456 | 0.3312 | 407.6s |

### Key Ablation Insights
1. **Individual Modalities**: Character TF-IDF significantly outperforms Word TF-IDF, while Stylometry alone provides a remarkably strong standalone baseline.
2. **Pairwise Synergies**: Adding Stylometry to either Word TF-IDF or Character TF-IDF produces consistent performance boosts.
3. **Full Synergy**: Combining all three modalities (Word + Character + Stylometry) achieves the highest balanced accuracy and macro F1, confirming that lexical, sub-word, and formatting features provide mutually complementary signals.

## 4. Task 3: Zero-Leakage Ensemble Evaluation

| Ensemble | Component Models | Mean Fold Bal. Acc | Std | Overall OOF Bal. Acc | OOF Macro F1 | Selected Weights per Fold |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Ens1_E04_E06` | Ens1 E04 E06 | 0.3796 | ±0.0175 | 0.3797 | 0.3655 | `[0.25, 0.25, 0.2, 0.25, 0.25]` |
| `Ens2_E02_E06` | Ens2 E02 E06 | 0.3770 | ±0.0190 | 0.3771 | 0.3623 | `[0.1, 0.1, 0.1, 0.1, 0.1]` |
| `Ens3_E07_E06` | Ens3 E07 E06 | 0.3474 | ±0.0266 | 0.3474 | 0.3317 | `[0.9, 0.9, 0.9, 0.9, 0.9]` |
