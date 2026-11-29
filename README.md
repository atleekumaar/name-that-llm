# Name That LLM — Competitive NLP Research & Modeling

Production-grade, leak-free machine learning and deep learning suite for the Kaggle **Name That LLM** competition.

## 📌 Competition Overview

The objective is to accurately predict which large language model (out of 18 candidate LLMs) generated a given response to a user prompt.

* **Dataset**: 2,699 training samples, 18 target model classes, 150 prompt groups (`prompt_id`).
* **Validation Strategy**: 5-fold `StratifiedGroupKFold` grouped strictly by `prompt_id` (`random_state=42`) ensuring **zero prompt leakage** across train/validation splits.

---

## 🏆 Current Leaderboard & Results Summary

| Stage / Model | Description | Grouped CV Balanced Acc | Macro F1 | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Ens1 (Champion)** | **Probability Blend: E04 (TF-IDF) + E06 (TF-IDF + Stylometry)** | **37.97%** | **36.55%** | **Current Best** |
| **E11** | MinMax Scaled Stylometry + TF-IDF (LOFO Selected) | 36.48% | 34.98% | Best Single Linear |
| **E06** | Word/Char TF-IDF + 47 Stylometric Features + LogReg | 34.56% | 33.12% | Feature Breakthrough |
| **E04** | Word + Char TF-IDF + Logistic Regression | 31.04% | 29.58% | Baseline Champion |
| **E02** | Character TF-IDF (2-5 n-grams) + LinearSVC | 30.01% | 27.97% | Baseline |
| **E03** | Word + Character TF-IDF + LinearSVC | 29.83% | 28.09% | Baseline |
| **E01** | Word TF-IDF + LinearSVC | 28.45% | 26.54% | Initial Baseline |
| **E15** | DistilBERT (`distilbert-base-uncased`) Fine-Tuning | 23.37% | 20.91% | Transformer Pilot |
| **E16** | DeBERTa-v3 (`microsoft/deberta-v3-base`) Fine-Tuning | 20.34% | 18.06% | Transformer Pilot |

---

## 🧠 Key Insights & Methodology

1. **Stylometry Beats Raw Semantics**: LLMs are often identifiable by stylistic signatures (sentence length variance, punctuation ratios, capitalization habits, markdown formatting quirks) rather than topic/content words. Adding 47 engineered stylometric features pushed performance from 31.04% to 34.56%.
2. **Probability Blending**: Ensembling the purely lexical model (E04) with the stylometry-augmented model (E06) yielded a significant jump to **37.97% Balanced Accuracy**, confirming complementary decision boundaries.
3. **Transformers Struggle Under Prompt Grouping**: Pretrained transformers (DistilBERT, DeBERTa-v3) overfit prompt-specific semantics during fine-tuning on small datasets (2.7k samples), failing to generalize as well to unseen prompts compared to regularized linear models with stylometric features.

---

## 📁 Repository Structure

```text
name-that-llm/
├── src/
│   ├── eda.py                     # Exploratory Data Analysis routines
│   ├── features.py                # Word and character TF-IDF extractors
│   ├── stylometric_features.py    # 47 handcrafted stylometric feature extractors
│   ├── advanced_features.py       # SVD dimensionality reduction & pipelines
│   ├── train.py                   # Stage 2 model training pipelines
│   ├── validate.py                # Leak-free StratifiedGroupKFold validation
│   ├── run_stage3.py              # Stage 3 feature extraction & benchmarking
│   ├── run_stage4.py              # Stage 4 hyperparameter tuning & LOFO ensembling
│   └── transformer/
│       ├── dataset.py             # PyTorch Dataset with dynamic tokenization
│       ├── models.py              # Sequence classification heads
│       ├── train_e15.py           # DistilBERT 5-fold training pipeline
│       └── train_e16.py           # DeBERTa-v3 5-fold training pipeline
├── tests/
│   ├── test_features.py           # Feature extraction unit tests
│   ├── test_validation.py         # Grouped CV leakage & stratification tests
│   ├── test_stage4.py             # Stage 4 reproducibility tests
│   └── test_transformer_pipeline.py # Tokenizer and model pipeline tests
├── reports/                       # Full benchmark logs, comparison tables, and plots
├── inspect_data.py                # Reproducible dataset inspection utility
├── requirements.txt               # Project dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/atleekumaar/name-that-llm.git
cd name-that-llm
pip install -r requirements.txt
```

### 2. Dataset Setup
Download and place competition files into `data/`:
```bash
kaggle competitions download -c name-that-llm -p data
# Extract train.csv, test.csv, sample_submission.parquet into data/
```

### 3. Run Validation Tests
Run the automated test suite to verify leak-free validation and feature stability:
```bash
python -m pytest tests/
```

### 4. Reproduce Experiments
* Run Stage 4 tuning & champion ensemble:
  ```bash
  python src/run_stage4.py
  ```
* Run DeBERTa-v3 transformer training:
  ```bash
  python src/transformer/train_e16.py
  ```

