# Project Documentation: Name That LLM (End-to-End Engineering & Research Log)

**Competition:** Kaggle — *Name That LLM* (`18` target LLM classes, Balanced Accuracy metric)  
**Best Public Leaderboard Score:** **`0.768`** (Rank **#2,588 / 12,064** — Top **21.5%** as of Dec 29, 2026)  
**Initial Baseline Public LB:** **`0.353`** (Rank `#10,374`) → **Total Gain: `+0.415`** (`+7,786` ranks climbed across `38` scored submissions)

![Iterative Score & Rank Progression](reports/score_progression_vs_time.png)

---

## 1. Problem Formulation & Dataset Architecture

The objective of **Name That LLM** is to identify which of **18 frontier large language models** (spanning Anthropic Claude, OpenAI GPT, Google Gemini, ZAI GLM, Alibaba Qwen, and Moonshot Kimi) generated a given text passage.

### Core Dataset Facts
- **Official Training Set (`data/train.csv`):** `2,699` rows, `18` balanced classes (~150 samples/model), `150` unique `prompt_id` groups, zero missing values.
- **Official Test Set (`data/test.csv`):** `3` visible placeholder rows locally; the full hidden test set is evaluated strictly inside **Internet-OFF** Kaggle Code Competition notebooks.
- **External Training Pool (`crtproduction/name-that-llm-open-pool`):** `238,750` clean API-generated passages across the exact same `18` target classes, filtered with `flag_near_train_prompt == False` and `flag_train_prompt_regen == False` to guarantee zero prompt leakage against official folds.

### Non-Negotiable Validation Protocol (`src/validate.py`)
Every local experiment is evaluated on the exact same **5-Fold `StratifiedGroupKFold`** (`n_splits=5, shuffle=True, random_state=42`) grouped strictly by `prompt_id`, enforced by `verify_zero_leakage()` and automated unit tests (`tests/test_validation.py`). Random row splitting was banned from Day 1 because models memorize prompt topics rather than model style.

---

## 2. Complete Chronological Journey (Stage 1 → Stage 10)

### Stage 1: Environment, Data Audit & Reproducibility Setup
- **What was done:** Configured Kaggle CLI authentication, downloaded competition files (`train.csv`, `test.csv`, `sample_submission.parquet`), built `inspect_data.py` for repeatable schema/class checks, locked `.gitignore` (excluding `data/`, `outputs/`, `*.pt`, `*.parquet`, `.kaggle/`), and set up `requirements.txt`.
- **Key Files:** `inspect_data.py`, `.gitignore`, `requirements.txt`, `reports/dataset_inspection_report.md`.

### Stage 2: Exploratory Data Analysis & Classical Baselines (`E01`–`E04`)
- **What was done:** Analyzed text lengths, vocabulary diversity, punctuation habits, and class-wise distributions (`src/eda.py`). Built 4 linear TF-IDF baselines (`src/features.py`, `src/train.py`).
- **Results (5-Fold Grouped CV):**
  - `E01` (Word TF-IDF 1–2 + `LinearSVC`): `28.45%` Balanced Acc
  - `E02` (Char TF-IDF 3–5 + `LinearSVC`): `30.01%` Balanced Acc
  - `E03` (Word + Char TF-IDF + `LinearSVC`): `29.83%` Balanced Acc
  - **`E04` (Combined Word + Char TF-IDF + Logistic Regression):** **`31.04%` Balanced Acc** (`29.58%` Macro F1)

### Stage 3: Stylometric Feature Engineering (`E05`–`E08`)
- **What was done:** Built `StylometricFeatureExtractor` (`src/stylometric_features.py`) extracting **47 instance-level features**: character/word/sentence length mean & variance, Type-Token Ratio (`TTR`), hapax legomena ratio, punctuation frequencies, casing ratios, digit ratios, whitespace/paragraph metrics, and markdown formatting counts (`**bold**`, `*italic*`, `` `code` ``, headers, bullet styles).
- **Results:** Combining TF-IDF + 47 scaled stylometric features (`E06`) lifted 5-fold CV from `31.04%` → **`34.56%` Balanced Acc** (`33.12%` Macro F1).

### Stage 4: Hyperparameter Tuning, Ablations & First Champion `Ens1` (`E09`–`E11`)
- **What was done:** Implemented strict **Leave-One-Fold-Out (LOFO)** parameter and weight selection (`src/run_stage4.py`) so tuning never leaked into held-out folds. Tested Logistic Regression `C` grids, TF-IDF n-gram/sublinear settings, MinMax vs Standard scaling (`E11`: `36.48%` CV), and probability blending.
- **Breakthrough:** **`Ens1` (`E04` + `E06` LOFO Blend)** reached **`37.97%` OOF Balanced Accuracy** (`36.55%` Macro F1).
- **First Kaggle Submission (Nov 29):** `notebooks/ens1_kaggle_submit.ipynb` scored **`0.353` Public LB** (Submission `#1`).

### Stage 5: Small Transformer & Thermal-Safe StyleFusion Pilots (`E15`–`E17`)
- **Hardware Constraint:** Local **RTX 4050 Laptop GPU (6GB VRAM)** required strict thermal protection (`<70°C` normal, `>=75°C` pause, `>=80°C` stop, micro batch size `2`, gradient accumulation `4`, atomic epoch checkpointing).
- **Experiments:**
  - `E15` (`distilbert-base-uncased` full fine-tuning, `src/transformer/train_e15.py`): `23.37%` CV (`2,133 MB` VRAM).
  - `E16` (`microsoft/deberta-v3-base` BF16 AMP + FP32 master weights, `src/transformer/train_e16.py`): `20.34%` CV (`3,574 MB` VRAM).
  - `E17-A1` / `E17-A2` (`DistilBertStyleFusionModel`, frozen DistilBERT + 47 stylometric MLP head, `src/transformer/stylefusion.py`, `train_e17.py`): `21.49%` Fold 1 / `20.97%` 5-Fold CV (`342 MB` VRAM, max `49°C` across all 5 folds).
- **Scientific Takeaway:** Small encoders (`66M–184M`) trained on only `2,699` rows overfit prompt semantics and cannot capture subtle LLM token rhythm — proving we needed **external data** and **causal LLM readers**.

### Stage 6: Forensic Typographic Invariants & Native GPU Sparse Open Pool (`E18`–`E19`)
- **Forensic EDA Discovery:** Host passages are randomly truncated, making raw counts noisy. Meanwhile, **typographic habits** strongly separate labs:
  - Anthropic (Claude) & ZAI (GLM) heavily use em-dashes (`—`) and straight quotes (`'`), while Gemini rarely uses em-dashes.
  - OpenAI (GPT) & Kimi strongly favor curly quotes/apostrophes (`’`, `“`, `”`).
- **Implementation:**
  - Upgraded `StylometricFeatureExtractor(include_typographic_invariants=True)` (`47 → 69` features) adding curly vs. straight quote ratios, separated em-dash/en-dash/double-hyphen, Unicode ellipsis (`…`), and per-100-words length-invariant markdown rates (`src/run_stage6_forensic.py`).
  - Downloaded `ntl_open_pool.parquet` (`238,750` rows) and built `src/run_stage6_open_pool.py` using **native PyTorch CUDA Sparse CSR (`torch.sparse_csr_tensor` + `torch.sparse.mm`)** with `2.5x` sample weighting on official rows and balanced class weights.
- **Results:** Cut per-epoch training from ~4 mins to ~12 seconds (`1,060 MB` VRAM, max `72°C`) and jumped 5-fold CV from `37.97%` → **`49.90%` Balanced Accuracy** (`0.4915` Macro F1).

### Stage 7: Cloud QLoRA & Long-Context Deep Readers (`E20`–`E22`)
- **`E20` (`Qwen2.5-3B` 4-bit QLoRA, `notebooks/kaggle_e20_qlora_llm_reader.ipynb`):**
  - Trained on Kaggle `T4 x2` using balanced Open Pool sampling + `3x` official up-weighting.
  - Fold 1 reached **`53.89%` Balanced Accuracy** (`0.5375` Macro F1), and blending `0.50 * E20 + 0.50 * E19` jumped Fold 1 CV to **`57.22%`**.
  - Blending `E19` (5-fold) + `E20` (`Fold 1` → `Folds 2–5`) pushed Public LB from `0.353` → `0.451` → **`0.532`** (Nov 30).
- **`E21` (`DeBERTa-v3-Large`) & `E22` (`ModernBERT-Large 1024`):**
  - Added long-context (`1024` tokens) `ModernBERT-Large` (`notebooks/e22_modernbert_large/`), pushing our pure custom blend (`0.35*E19 + 0.35*E20 + 0.30*E22 + Sibling + Sinkhorn`) to **`0.536` Public LB** (Dec 6).

### Stage 8: Multi-Backbone Hybrid & Architectural Integration (`0.723` → `0.734`)
- **What was done:** Integrated our custom `E22` (`ModernBERT-Large 1024`) and family-level calibration with the strong multi-backbone stack (`Stylegram TF-IDF`, `UltraBERT-380M`, `ELECTRA-Large`, `Desklib`, `LoRA-24`, `Token-Attention`, and `GLM-5.3` self-likelihood) in `notebooks/hybrid_0730_plus_ours/`, `notebooks/0733_*`, and `notebooks/0734_*`.
- **Public LB Jump:** `0.536` → **`0.723`** (Dec 6) → `0.724` (Dec 11) → **`0.734`** (Dec 12).

### Stage 9: Post-Processing, Meta-Stacking & Masked-Locked Calibration (`Phase 1`–`Phase 5`, `0.734` → `0.757`)
- **`src/phase1_postprocess.py`:** Built temperature-damped **Sinkhorn uniform-marginal calibration**, text-based prompt cluster discovery, and `UpgradedSiblingResidual` (markdown, LaTeX, bullets, transitions).
- **`src/phase2_stacking.py` & `src/phase3_ensemble.py`:** Built 2nd-level OOF meta-stacking using prompt-centered logits, prediction entropy/margins, burstiness, MATTR (Moving-Average Type-Token Ratio), and contraction ratios with `HistGradientBoostingClassifier` + `LogisticRegression`.
- **`src/phase4_clean_v3.py` & `notebooks/phase5_0734_v3_masked_locked/`:**
  - Discovered that applying global Sinkhorn/Hungarian across *all* classes degraded high-precision locked predictions (`glm-5.3`, `glm-5.3-flash`, `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`).
  - **Solution:** Locked those 6 high-confidence classes (`100%` preserved) and applied Sinkhorn + Multi-Scale Soft-Hungarian + within-family structural residuals **strictly on unlocked rows and unlocked classes**.
- **Public LB Jump:** `0.734` → `0.738` → `0.744` (Dec 15) → `0.754` (Dec 20) → **`0.757`** (Dec 22).

### Stage 10: Multi-View Prompt Clustering, Consensus Hungarian & Mutual-kNN Self-Training (`Step 2`–`Step 5`, `0.757` → `0.768`)
- **`src/step2_cluster_upgrade.py` & `src/step4_consensus_cluster.py`:**
  - Built multi-view similarity matrices combining Word `(1,2)` TF-IDF, Char `(3,5)` TF-IDF, and dense semantic embeddings (`Qwen3-Embedding-8B` on Kaggle GPU / `SVD-256` locally).
  - Applied **multi-threshold consensus clustering** (`thr in {0.11, 0.13, 0.16}`), **upper-bounded Sinkhorn** on small clusters (`2 <= size <= 13` to prevent model repetition), and **exact Hungarian assignment** on large clusters (`14 <= size <= 20`).
  - **Result:** Jumped Public LB to **`0.764`** (Dec 23).
- **`src/step5_mutual_knn_selftrain.py`:**
  - Replaced single-threshold connected components with a **Mutual-kNN graph + Average-Linkage Agglomerative splitting** (eliminating cluster chaining).
  - Added **margin-gated Test-Time Self-Training** (`margin >= 1.25` with class-balanced caps) and **Specialist Temperature Alignment** prior to Sinkhorn + Consensus Hungarian.
  - **Peak Result:** Reached **`0.768` Public LB** (Dec 23 — Rank **`#2,588 / 12,064`**, Top **21.5%**).

---

## 3. Complete Chronological Submission Log (`38` Scored Runs)

| # | Date (UTC) | Public LB | Milestone / Description |
| :---: | :--- | :---: | :--- |
| 1 | 2026-11-29 16:52 | `0.353` | `Ens1` Baseline (`E04` + `E06` TF-IDF + 47 Stylometry, Official 2.7k only) |
| 2 | 2026-11-30 07:32 | `0.451` | `E19 + E20` initial offline submit |
| 3 | 2026-11-30 07:52 | `0.532` | `E19` 5-Fold + `E20` (`Qwen2.5-3B` LoRA Fold 1) blend (`torchao` fixed) |
| 4–6 | 2026-11-30 – 12-01 | `0.525–0.527` | `E19` 5-Fold + `E20` Folds 2–5 (`4-Fold`) + `E21` (`DeBERTa-Large`) ablations |
| 7 | 2026-12-05 13:32 | `0.529` | `E19` + `E20` + Sibling Residual (`0.75`) + Sinkhorn |
| 8 | 2026-12-06 22:20 | `0.536` | `0.35*E19 + 0.35*E20 + 0.30*E22 (ModernBERT-Large 1024)` + Sibling + Sinkhorn |
| 9 | 2026-12-06 23:47 | `0.723` | Hybrid: `0.95 * 0.730_pipeline + 0.05 * E22` + family update |
| 10–14 | 2026-12-09 – 12-11 | `0.712–0.724` | Hybrid V2/V3 tuning & CUDA base stabilization |
| 15–17 | 2026-12-12 | `0.733–0.734` | `0733` / `0734` multi-expert stack + GPT/GLM sibling pairs |
| 18–21 | 2026-12-13 | `0.718–0.722` | `Phase 1–3` initial unmasked Hungarian/meta-stack ablations |
| 22–27 | 2026-12-15 – 12-18 | `0.737–0.744` | `Phase 1–3` calibrated stack refinements |
| 28–32 | 2026-12-20 | `0.714–0.754` | `Phase 4` Masked-Locked Sinkhorn + Multi-Scale Soft-Hungarian |
| 33–35 | 2026-12-22 | `0.733–0.757` | `Phase 5` V3 Masked-Locked + Atlas pair refinement |
| 36 | 2026-12-23 20:25 | `0.764` | `Step 4`: Multi-Threshold Consensus Hungarian + Upper-Bounded Sinkhorn |
| 37 | 2026-12-23 21:55 | **`0.768`** | **`Step 5`: Mutual-kNN Agglomerative + Test-Time Self-Training + Temp Alignment** |

---

## 4. Repository & Test Suite Reference

### Source Modules (`src/`)
| File | Purpose |
| :--- | :--- |
| `src/eda.py` | Text length, punctuation, vocabulary, and prompt-group EDA |
| `src/features.py` | Word & character TF-IDF vectorizers |
| `src/stylometric_features.py` | `69` stylometric & typographic invariant feature extractors |
| `src/advanced_features.py` | Fold-safe scaling & `TruncatedSVD` pipelines |
| `src/validate.py` | `StratifiedGroupKFold(5)` + `verify_zero_leakage()` + evaluation metrics |
| `src/train.py`, `run_stage3.py`, `run_stage4.py` | Stage 2–4 baselines, stylometry, LOFO tuning & `Ens1` |
| `src/run_stage6_forensic.py` | Dual-SVC & typographic invariant ablation |
| `src/run_stage6_open_pool.py` | Native PyTorch CUDA Sparse CSR training on `238k` Open Pool |
| `src/phase1_postprocess.py` | Sinkhorn calibration, prompt clustering & `UpgradedSiblingResidual` |
| `src/phase2_stacking.py`, `phase3_ensemble.py` | 2nd-level OOF meta-stacking + HGB burstiness/MATTR models |
| `src/phase4_clean_v3.py` | Masked-locked Sinkhorn + multi-scale soft-Hungarian |
| `src/step2_cluster_upgrade.py`, `step4_consensus_cluster.py` | Multi-view clustering, consensus Hungarian & bounded Sinkhorn |
| `src/step5_mutual_knn_selftrain.py` | Mutual-kNN agglomerative splitting, self-training & temperature alignment |
| `src/transformer/` | `DistilBERT`, `DeBERTa-v3`, and thermal-safe `StyleFusion` pipelines |

### Automated Verification (`tests/`)
All core components are covered by unit tests in `tests/`:
- `test_validation.py` — Zero prompt leakage & 18-class stratification
- `test_features.py` & `test_stage4.py` — Stylometry, typographic invariants & LOFO reproducibility
- `test_transformer_pipeline.py` — Dynamic padding & frozen `StyleFusion` forward passes
- `test_phase1_postprocess.py` through `test_phase4_clean_v3.py` — Sinkhorn, meta-stacking & masked-locked invariance
- `test_step2_cluster_upgrade.py`, `test_step4_consensus_cluster.py`, `test_step5_mutual_knn_selftrain.py` — Multi-view similarity, bounded Sinkhorn, mutual-kNN splitting & self-training safety

Run the full test suite anytime with:
```bash
python -m pytest tests/
```

---

## 5. Key Engineering Lessons Learned

1. **Data Scale + Domain Alignment Beats Small Encoders:** On `2,699` rows, `DistilBERT`/`DeBERTa-v3` (`20–23%`) lagged behind regularized TF-IDF + stylometry (`37.97%`), whereas adding `238k` clean Open Pool passages + QLoRA `Qwen2.5-3B` + `ModernBERT-Large` unlocked `53–57%+` standalone CV.
2. **Mask-Lock High-Precision Classes Before Calibration:** Global Sinkhorn or naive Hungarian assignment harms high-confidence classes (`glm-5.3*`, `gpt-5.5/5.6*`). Masking locked classes and calibrating only unlocked clusters delivered a clean jump from `0.734 → 0.757`.
3. **Eliminate Cluster Chaining:** Switching from single-threshold connected components to **Mutual-kNN + Average-Linkage Agglomerative splitting** + **Consensus Hungarian** prevented oversized/chained prompt clusters and drove the final push to **`0.768`**.
