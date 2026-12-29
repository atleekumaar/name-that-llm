# Name That LLM — Competitive NLP, QLoRA & Forensic Attribution Suite

![Competition](https://img.shields.io/badge/Kaggle-Name%20That%20LLM-20BEFF?style=flat-square&logo=kaggle)
![Best Public LB](https://img.shields.io/badge/Best%20Public%20LB-0.768-success?style=flat-square)
![Validation](https://img.shields.io/badge/CV-5--Fold%20StratifiedGroupKFold-blue?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-PyTorch%20%7C%20QLoRA%20%7C%20CUDA%20Sparse%20%7C%20Scikit--Learn-orange?style=flat-square)

Production-grade, leak-free research and modeling repository for the Kaggle **Name That LLM** competition — classifying which of **18 frontier LLMs** generated a given response.

Starting from a `0.353` TF-IDF + stylometry baseline, this pipeline systematically scaled through external Open Pool scaling, native GPU sparse training, 4-bit QLoRA LLM readers, masked-locked Sinkhorn calibration, and multi-view prompt-cluster consensus assignment to reach **`0.768` Public LB**.

---

## 🏆 Leaderboard & Experimental Progression

![Public LB Score Progression vs Time](reports/score_progression_vs_time.png)

| Milestone / Stage | Architecture & Key Innovation | Public LB | Local 5-Fold CV |
| :--- | :--- | :---: | :---: |
| **Step 5 + Atlas + Consensus** | **Cross-Family Atlas + Mutual-kNN Agglomerative + Test-Time Self-Training + Temperature-Aligned Sinkhorn** | **0.768** | — |
| **Step 4 Consensus Cluster** | Multi-Threshold Consensus Hungarian + Upper-Bounded Small-Cluster Sinkhorn | 0.764 | — |
| **Phase 4–5 Clean Masked-Locked** | Locked GLM/GPT-5.x Classes + Masked Sinkhorn + Within-Family Structural Residual | 0.757 | — |
| **Phase 1–3 Calibrated Stack** | Sibling Residual + OOF Meta-Stacking + HGB Burstiness Calibration | 0.744 | — |
| **Hybrid 0730 + ModernBERT** | Multi-Expert Stack + Margin-Gated `E22` (`ModernBERT-Large 1024`) | 0.723 | — |
| **E19 + E20 + E22 + Sinkhorn** | 5-Fold GPU Open-Pool Linear + 4-Fold `Qwen2.5-3B` QLoRA + `ModernBERT-Large` + Sinkhorn | 0.536 | — |
| **E19 + E20 QLoRA Blend** | `E19` (5-Fold Open Pool GPU Sparse Linear) + `E20` (`Qwen2.5-3B` 4-bit QLoRA) | 0.532 | **57.22%** *(F1)* |
| **E19 (GPU Sparse Open Pool)** | `238,750` Open Pool + `69` Typographic Invariants via `torch.sparse.mm` | — | **49.90%** |
| **Ens1 (Official-Only Champion)** | `E04` (Word/Char TF-IDF) + `E06` (47 Stylometric Features) LOFO Blend | 0.353 | **37.97%** |
| **E15 / E16 / E17-A2** | Small Encoder Fine-Tuning (`DistilBERT`, `DeBERTa-v3-base`, `StyleFusion`) | — | 20.34%–23.37% |

---

## 🧠 Core Engineering & Research Breakthroughs

### 1. Leak-Free Validation & Thermal-Safe Local Training
- **Strict Grouped CV:** All local benchmarks use 5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)` grouped by `prompt_id` across `2,699` official samples (`150` prompt groups), verified for **zero prompt overlap**.
- **Native CUDA Sparse CSR (`E19`):** Instead of slow CPU `LinearSVC` or memory-heavy dense conversion on `241k × 110k` TF-IDF matrices, `src/run_stage6_open_pool.py` uses `torch.sparse_csr_tensor` + `torch.sparse.mm` with live `nvidia-smi` thermal protection, cutting 5-fold training from ~2 hours to minutes with `<1.1 GB` VRAM.

### 2. Typographic Invariants & Stylometric Fingerprinting (`69` Features)
- `src/stylometric_features.py` captures lab-level writing habits invariant to passage truncation:
  - **Quotation & Dash Signatures:** Curly (`’`, `“`, `”`) vs. straight (`'`, `"`) quotes, em-dash (`—`) vs. en-dash (`–`) vs. `--`, and Unicode ellipsis (`…`).
  - **Length-Normalized Rates:** Per-100-word markdown densities (headers, bullet styles, inline/block code, bold/italic) and lexical diversity (`TTR`, hapax legomena).

### 3. Multi-Family Deep Readers (`E20`–`E22`)
- **`E20` (`Qwen2.5-3B` 4-bit QLoRA):** Trained on Kaggle `T4 x2` with balanced Open Pool sampling + `3x` official competition up-weighting, capturing subtle token rhythm missed by n-grams.
- **`E21` (`DeBERTa-v3-Large`) & `E22` (`ModernBERT-Large 1024`):** Long-context encoder diversity trained to sharpen mid-passage attribution.

### 4. Masked-Locked Calibration & Multi-View Prompt Clustering (`Phase 1–5`, `Step 2–5`)
- **Locked-Class Protection (`src/phase4_clean_v3.py`):** Preserves high-precision locked predictions (`glm-5.3`, `glm-5.3-flash`, `gpt-5.5`, `gpt-5.6-*`) without probability drift, applying Sinkhorn calibration strictly on unlocked classes.
- **Multi-View Similarity & Mutual-kNN (`src/step4_consensus_cluster.py`, `src/step5_mutual_knn_selftrain.py`):** Combines Word `(1,2)` TF-IDF, Char `(3,5)` TF-IDF, and dense embeddings (`Qwen3-Embedding-8B` / SVD-256) with mutual-kNN agglomerative clustering, upper-bounded Sinkhorn on small clusters, consensus Hungarian assignment on large clusters, and margin-gated test-time self-training.

---

## 📊 Exploratory Analysis & Diagnostic Visuals

### Forensic EDA Across All 18 LLMs
| Word Length Distribution | Character & Punctuation Signatures |
| :---: | :---: |
| ![Word Length Distribution](reports/eda_word_length_distribution.png) | ![Character and Punctuation EDA](reports/eda_character_and_punctuation.png) |

### Model Confusion Matrices (18-Class Grouped CV)
| Classical Baseline (`E04`: TF-IDF + LogReg) | Transformer Pilot (`E16`: DeBERTa-v3-base) |
| :---: | :---: |
| ![Baseline Confusion Matrix](reports/confusion_matrix.png) | ![E16 DeBERTa Confusion Matrix](reports/e16_confusion_matrix.png) |

---

## 📁 Repository Structure

```text
name-that-llm/
├── src/
│   ├── eda.py                       # Exploratory data analysis & visualization
│   ├── features.py                  # Word & character TF-IDF extractors
│   ├── stylometric_features.py      # 69 stylometric + typographic invariant features
│   ├── advanced_features.py         # Scaling & SVD feature pipelines
│   ├── train.py / validate.py       # Stage 2 baselines & leak-free StratifiedGroupKFold
│   ├── run_stage3.py / run_stage4.py# Stylometry benchmarking, LOFO tuning & Ens1 blend
│   ├── run_stage6_forensic.py       # Dual-SVC & typographic invariant ablations
│   ├── run_stage6_open_pool.py      # Native GPU sparse CSR training on 238k Open Pool
│   ├── phase1_postprocess.py        # Prompt cluster discovery, Sinkhorn & sibling residual
│   ├── phase2_stacking.py           # OOF meta-stacking
│   ├── phase3_ensemble.py           # HGB burstiness & ensemble calibration
│   ├── phase4_clean_v3.py           # Masked-locked Sinkhorn + multi-scale soft-Hungarian
│   ├── step2_cluster_upgrade.py     # Prompt-cluster refinement
│   ├── step4_consensus_cluster.py   # Multi-threshold consensus Hungarian + bounded Sinkhorn
│   ├── step5_mutual_knn_selftrain.py# Mutual-kNN clustering + test-time self-training
│   └── transformer/
│       ├── dataset.py / models.py   # Dynamic padding & transformer wrappers
│       ├── stylefusion.py           # DistilBERT + stylometric fusion architecture
│       └── train_e15.py / e16 / e17 # DistilBERT, DeBERTa-v3 & thermal-safe StyleFusion
├── notebooks/                       # Reproducible Kaggle training & offline submit notebooks
├── tests/                           # Automated unit tests for leakage, features & clustering
├── reports/                         # JSON metrics, comparison reports & confusion matrices
├── inspect_data.py                  # Competition dataset inspection utility
└── requirements.txt                 # Python dependencies
```

---

## 🚀 Quickstart & Verification

### 1. Environment & Data Setup
```bash
git clone https://github.com/atleekumaar/name-that-llm.git
cd name-that-llm
pip install -r requirements.txt
kaggle competitions download -c name-that-llm -p data
```

### 2. Run Automated Test Suite
Verifies zero prompt leakage, typographic feature extraction, masked Sinkhorn, consensus clustering, and mutual-kNN self-training:
```bash
python -m pytest tests/
```

### 3. Reproduce Local Experiments
```bash
# Stage 4 Champion Baseline (Official 2.7k rows)
python src/run_stage4.py

# Stage 6B GPU-Accelerated Open Pool Training (238k+ rows)
python src/run_stage6_open_pool.py
```
