# Project Monograph: Name That LLM — End-to-End Engineering, Modeling & Competition Log

**Competition:** Kaggle — *Name That LLM* (`18` target LLM classes | Metric: **Balanced Accuracy**)  
**Best Public Leaderboard Score:** **`0.768`** (Rank **`#2,588 / 12,064`** — Top **21.5%** as of Dec 29, 2026)  
**Initial Baseline Public LB:** **`0.353`** (Rank `#10,374`)  
**Total Improvement:** **`+0.415` Public LB** (`+7,786` ranks climbed across `38` scored submissions)

![Iterative Score & Rank Progression](reports/score_progression_vs_time.png)

---

## 1. Competition Overview, Target Taxonomy & Data Forensics

### 1.1 Objective
Given an AI-generated text passage, predict which of **18 frontier Large Language Models** authored it. Because evaluation uses **Balanced Accuracy** (macro-averaged recall across all 18 classes), rare or sibling-confused classes carry equal weight to dominant classes.

### 1.2 The 18 Target LLM Classes (6 Model Labs)
| Lab / Family | Candidate Models (`18` Total) | Primary Typographic / Stylistic Habits |
| :--- | :--- | :--- |
| **Anthropic (Claude)** | `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5` | Heavy em-dash (`—`) usage, straight apostrophes (`'`), structured markdown transitions |
| **OpenAI (GPT)** | `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` | Curly quotes & apostrophes (`’`, `“`, `”`), distinct bulleting & bolding density |
| **Google (Gemini)** | `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` | Near-zero em-dash usage, distinct markdown header & list cadence |
| **Zhipu / ZAI (GLM)** | `glm-5.3`, `glm-5.3-flash` | Em-dash (`—`) + straight quotes (`'`), specific reasoning/closing transitions |
| **Alibaba (Qwen)** | `qwen3.8-max` | Distinct lexical/syntactic distribution; low representation in external pools |
| **Moonshot (Kimi)** | `kimi-k3` | Curly typographic habits overlapping partially with OpenAI |

### 1.3 Datasets & Leakage Safeguards
- **Official Training Set (`data/train.csv`):** `2,699` passages, `18` balanced classes (`149–150` rows/class), `150` unique `prompt_id` groups, `0` missing values.
- **Official Test Set (`data/test.csv`):** `3` visible placeholder rows locally; hidden test set is evaluated strictly inside **Internet-OFF** Kaggle Code Competition notebooks.
- **External Open Pool (`data/open_pool/ntl_open_pool.parquet`):** `238,750` community-collected passages (`crtproduction/name-that-llm-open-pool`) across the exact `18` target classes. All `flag_near_train_prompt` and `flag_train_prompt_regen` flags were verified `False` (`0` overlap with official train prompts).
- **Critical Forensic Finding:** Competition passages were **truncated to random lengths** by the host, making raw `char_count` and `word_count` weak/noisy signals compared to **length-invariant per-100-word typographic rates**.

---

## 2. Leak-Free Validation & Calibration Protocol

### 2.1 Primary Cross-Validation (`src/validate.py`)
- **Splitter:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped strictly by `prompt_id`.
- **Zero-Leakage Guarantee:** `verify_zero_leakage()` asserts `train_prompts ∩ val_prompts == ∅` for every fold, backed by `tests/test_validation.py`.
- **Why Grouping Matters:** Every prompt is answered by multiple models; random row splits allow models to memorize prompt topic words rather than authorial style, inflating offline CV artificially.

### 2.2 Leave-One-Fold-Out (LOFO) Selection Protocol
All hyperparameter grids (`C`, TF-IDF weighting, scaling), ensemble blend weights, Sinkhorn temperatures, and post-processing thresholds are tuned strictly using **out-of-fold LOFO** (`4` training folds select parameters evaluated on the `5th` held-out fold) — never tuned on the validation fold itself.

---

## 3. Detailed Stage-by-Stage Engineering Log (`Stage 1 → Stage 10`)

### Stage 1: Workspace Automation & Dataset Inspection (`inspect_data.py`)
- Authenticated Kaggle CLI, downloaded official competition files into `data/`, created reproducible inspection script `inspect_data.py`, and enforced strict `.gitignore` rules (`data/`, `outputs/`, `*.pt`, `*.parquet`, `.kaggle/`, credentials excluded).

### Stage 2: Exploratory Data Analysis & TF-IDF Baselines (`E01`–`E04`)
- **Modules:** `src/eda.py`, `src/features.py`, `src/train.py`.
- **Experiments (5-Fold Grouped CV):**
  - `E01` — Word TF-IDF `(1, 2)` + `LinearSVC`: `28.45%` Balanced Accuracy
  - `E02` — Char TF-IDF `(3, 5)` + `LinearSVC`: `30.01%` Balanced Accuracy
  - `E03` — Combined Word + Char TF-IDF + `LinearSVC`: `29.83%` Balanced Accuracy
  - **`E04` — Combined Word + Char TF-IDF + `LogisticRegression`:** **`31.04%` Balanced Accuracy** (`29.58%` Macro F1)

### Stage 3: 47-Feature Stylometric Engineering (`E05`–`E08`)
- **Module:** `src/stylometric_features.py`, `src/advanced_features.py`, `src/run_stage3.py`.
- **47 Engineered Features:** Character/word/sentence counts, sentence length mean & variance, average word length, Type-Token Ratio (`TTR`), hapax legomena ratio, 15 punctuation ratios, uppercase/lowercase/title-case ratios, digit/numeric token ratios, whitespace/paragraph metrics, and 11 markdown formatting patterns (`**bold**`, `*italic*`, `` `code` ``, ```` ``` ````, headers, blockquotes, horizontal rules, `*`/`-`/`+`/numbered lists).
- **Result (`E06`):** Word + Char TF-IDF + 47 Scaled Stylometric Features + `LogisticRegression` jumped CV to **`34.56%` Balanced Accuracy** (`33.12%` Macro F1).

### Stage 4: LOFO Tuning, Ablations & First Champion `Ens1` (`E09`–`E11`)
- **Module:** `src/run_stage4.py`.
- **Key Findings:**
  - `E09` (`C` tuning via LOFO): Optimal `C` selected per fold (`4.0`–`8.0`).
  - `E11` (`MinMaxScaler` on stylometry): Reached **`36.48%` Balanced Accuracy** (`34.98%` Macro F1).
  - **`Ens1` (`0.25 * P(E06) + 0.75 * P(E04)` LOFO Blend):** Reached **`37.97%` OOF Balanced Accuracy** (`36.55%` Macro F1).
- **First Kaggle Submission (Nov 29):** `notebooks/ens1_kaggle_submit.ipynb` achieved **`0.353` Public LB**.

### Stage 5: Small Encoder & Thermal-Safe `StyleFusion` Pilots (`E15`–`E17`)
- **Hardware & Thermal Protocol:** Local **NVIDIA RTX 4050 Laptop GPU (6GB VRAM)** ran under strict thermal protection (`<70°C` normal, `75–79°C` cooling pause, `>=80°C` emergency stop, micro-batch `2`, grad accum `4`, atomic checkpointing).
- **Experiments:**
  - `E15` (`distilbert-base-uncased`, `max_len=384`, FP16, `src/transformer/train_e15.py`): **`23.37%` CV** (`2,133 MB` VRAM).
  - `E16` (`microsoft/deberta-v3-base`, `max_len=384`, `src/transformer/train_e16.py`): **`20.34%` CV** (`3,574.7 MB` VRAM).
    - *Engineering Fix:* `transformers` defaulted DeBERTa weights to FP16 causing AdamW `NaN` gradients; resolved by loading `FP32` master weights with `bfloat16` AMP and `FP32` loss.
  - `E17-A1` / `E17-A2` (`DistilBertStyleFusionModel`, `src/transformer/stylefusion.py`, `train_e17.py`): Frozen DistilBERT (`66.36M` params) + 2-layer MLP fusing 768-d `[CLS]` + 47-d scaled stylometry (`214,034` trainable params). Achieved `21.49%` Fold 1 (`67°C`) and **`20.97%` 5-Fold CV** (`342 MB` VRAM, max `49°C`).
- **Conclusion:** Small encoders (`66M–184M`) on `2,699` rows overfit prompt topics and cannot match regularized TF-IDF + stylometry (`37.97%`).

### Stage 6: Typographic Invariants & Native CUDA Sparse Open Pool (`E18`–`E19`)
- **Typographic Upgrade (`47 → 69` Features):** Added `include_typographic_invariants=True` in `src/stylometric_features.py`:
  - Curly single (`’`, `‘`) & double (`“`, `”`) quote rates vs. straight quotes (`'`, `"`), plus `curly_vs_straight_ratio`.
  - Separated em-dash (`—`), en-dash (`–`), double-hyphen (`--`), and Unicode ellipsis (`…`).
  - Length-invariant **per-100-word** markdown & punctuation rates + 5 binary typographic flags (`has_em_dash`, `has_curly_single`, `has_curly_double`, etc.).
- **Dual-SVC Official-Only Ablation (`src/run_stage6_forensic.py`):** Confirmed `CalibratedClassifierCV(LinearSVC)` on 2.7k rows saturates at `36.08%` (`E18-Ens`), proving data volume was the primary bottleneck.
- **Native GPU Sparse Open Pool (`src/run_stage6_open_pool.py`):**
  - Replaced `pd.Series.value_counts()` with `collections.Counter` (5.5x faster feature extraction: `397s → 72.4s` for `241k` rows).
  - Replaced slow CPU `LinearSVC` (~20 min/fold) and dense `.toarray()` (~3.7 min/epoch) with **native PyTorch `torch.sparse_csr_tensor` + `torch.sparse.mm`** (`batch_size=2048`, `2.5x` sample weight on official rows, balanced class weights).
  - **Result (`E19-A_GPU_Linear_OpenPool`):** Cut runtime to ~12s/epoch (`1,060 MB` VRAM, max `72°C`) and jumped 5-Fold Grouped CV from `37.97%` → **`49.90%` Balanced Accuracy** (`0.4915` Macro F1).

### Stage 7: Cloud QLoRA & Long-Context Deep Readers (`E20`–`E22`)
- **`E20` (`Qwen2.5-3B` 4-bit QLoRA, `notebooks/kaggle_e20_qlora_llm_reader.ipynb`):**
  - Quantized NF4 (`bitsandbytes`), LoRA (`r=16, lora_alpha=32`, dropout `0.05` on `q/k/v/o/gate/up/down_proj`), `29.97M` trainable params (`0.96%`).
  - Trained on Kaggle `T4 x2` using balanced Open Pool (`2,000–3,000`/class) + `3x` official train up-weighting.
  - Fold 1 scored **`53.89%` Balanced Accuracy** (`0.5375` Macro F1); blending `0.50 * E20 + 0.50 * E19` reached **`57.22%` Fold 1 CV**.
  - **Offline Inference Trick:** Loaded trained 4-bit LoRA adapters directly onto FP16 `Qwen2.5-3B` base (`qwen-lm/qwen2.5/transformers/3b/1`) in Internet-OFF Kaggle notebooks (`notebooks/submit_e19_e20/`), jumping Public LB from `0.353` → `0.451` → **`0.532`** (Nov 30).
- **`E21` (`DeBERTa-v3-Large`) & `E22` (`ModernBERT-Large 1024`):**
  - Added long-context (`max_length=1024`) `ModernBERT-Large` (`notebooks/e22_modernbert_large/`) to capture mid-to-late passage style transitions, lifting custom blend (`0.35*E19 + 0.35*E20 + 0.30*E22 + Sibling + Sinkhorn`) to **`0.536` Public LB** (Dec 6).

### Stage 8: Multi-Backbone Hybrid Stack (`0.723` → `0.734`)
- Combined our custom `E22` (`ModernBERT-Large 1024`) and family-level calibration with the complementary multi-architecture stack (`Stylegram TF-IDF`, `UltraBERT-380M`, `ELECTRA-Large`, `Desklib`, `LoRA-24`, `Token-Attention`, `GLM-5.3` self-likelihood, and GPT/GLM sibling pair heads) across `notebooks/hybrid_0730_plus_ours/`, `0733_*`, and `0734_*`.
- **Public LB Progression:** `0.536` → **`0.723`** (Dec 6) → `0.724` (Dec 11) → **`0.734`** (Dec 12).

### Stage 9: Post-Processing, Meta-Stacking & Masked-Locked Calibration (`Phase 1`–`Phase 5`, `0.734` → `0.757`)
- **Phase 1 (`src/phase1_postprocess.py`):**
  - **Temperature-Damped Sinkhorn-Knopp Calibration:** Pushes column marginals toward uniform `N / K` (`damping=0.5`, `n_iters=20`) to directly optimize Balanced Accuracy.
  - **Prompt Cluster Discovery:** Chunked sparse TF-IDF `(1, 2)` cosine similarity clustering (`sim_threshold=0.28`, `max_cluster_size=18`) without touching `prompt_id`.
  - **`UpgradedSiblingResidual`:** Linear residual over markdown, LaTeX, bullet, and transition features.
- **Phase 2 & 3 (`src/phase2_stacking.py`, `src/phase3_ensemble.py`):**
  - 2nd-level OOF Meta-Stacker (`HistGradientBoostingClassifier` + `LogisticRegression`) combining prompt-centered logits, prediction margins/entropy, burstiness, **MATTR** (Moving-Average Type-Token Ratio), and contraction ratios (`0.734 → 0.744` Public LB, Dec 15).
- **Phase 4 & 5 (`src/phase4_clean_v3.py`, `notebooks/phase5_0734_v3_masked_locked/`):**
  - **Key Insight:** Unmasked Sinkhorn/Hungarian degraded high-precision locked predictions (`glm-5.3`, `glm-5.3-flash`, `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`).
  - **Masked-Locked Solution:** Froze those `6` high-confidence classes (`100%` preserved) and ran Sinkhorn + Multi-Scale Soft-Hungarian + within-family structural residuals **strictly on unlocked rows and unlocked classes**, lifting Public LB from `0.744` → `0.754` (Dec 20) → **`0.757`** (Dec 22).

### Stage 10: Multi-View Consensus & Mutual-kNN Self-Training (`Step 2`–`Step 5`, `0.757` → `0.768`)
- **Step 2 & Step 4 (`src/step2_cluster_upgrade.py`, `src/step4_consensus_cluster.py`):**
  - Built **Multi-View Similarity Matrices** fusing Word `(1,2)` TF-IDF, Char `(3,5)` TF-IDF, and dense embeddings (`Qwen3-Embedding-8B` on Kaggle / `SVD-256` locally).
  - Applied **Multi-Threshold Consensus Clustering** (`thr ∈ {0.11, 0.13, 0.16}`), **Upper-Bounded Sinkhorn** on small clusters (`2 ≤ size ≤ 13` to prevent model repetition), and **Exact Hungarian Assignment** on large clusters (`14 ≤ size ≤ 20`), reaching **`0.764` Public LB** (Dec 23).
- **Step 5 (`src/step5_mutual_knn_selftrain.py`):**
  - **Mutual-kNN Agglomerative Splitting:** Constructed a mutual-kNN graph (`k=20`, `min_thr=0.11`) where `i ∈ top-k(j) ∧ j ∈ top-k(i)` to eliminate single-link chaining, splitting any component `> 18` via Average-Linkage Agglomerative Clustering.
  - **Margin-Gated Test-Time Self-Training:** Trained a class-balanced `char_wb` + word TF-IDF linear head on official `train.csv` + high-confidence test pseudo-labels (`margin >= 1.25`, capped at `80`/class).
  - **Specialist Temperature Alignment:** Aligned logits prior to Sinkhorn + Consensus Hungarian, achieving our **Peak Public LB of `0.768`** (Dec 23 — Rank **`#2,588 / 12,064`**, Top **21.5%**).

---

## 4. Complete Chronological Submission Log (`38` Scored Runs)

| # | Date (UTC) | Public LB | Milestone / Description |
| :---: | :--- | :---: | :--- |
| 1 | 2026-11-29 16:52 | `0.353` | `Ens1` Baseline (`E04` + `E06` TF-IDF + 47 Stylometry, Official 2.7k only) |
| 2 | 2026-11-30 07:32 | `0.451` | `E19 + E20` initial offline submit |
| 3 | 2026-11-30 07:52 | `0.532` | `E19` 5-Fold + `E20` (`Qwen2.5-3B` LoRA Fold 1) blend (`torchao` fixed) |
| 4 | 2026-11-30 20:00 | `0.525` | `E19` 5-Fold + `E20` Fold 2 & 3 `Qwen2.5-3B` LoRA blend |
| 5 | 2026-12-01 06:26 | `0.527` | `E19` 5-Fold + `E20` 4-Fold (`F2–F5`) `Qwen2.5-3B` 50/50 blend |
| 6 | 2026-12-01 10:17 | `0.524` | 3-Family Blend: `0.40*E19 + 0.30*E20(4f) + 0.30*E21(DeBERTa-Large F1)` |
| 7 | 2026-12-05 13:32 | `0.529` | `E19(5f) + E20(4f)` 50/50 + Sibling Residual (`0.75`) + Sinkhorn |
| 8 | 2026-12-06 22:20 | `0.536` | `0.35*E19 + 0.35*E20 + 0.30*E22(ModernBERT-Large 1024)` + Sibling + Sinkhorn |
| 9 | 2026-12-06 23:47 | `0.723` | Hybrid: `0.95 * 0.730_pipeline + 0.05 * E22(ModernBERT-1024)` + family update |
| 10–14 | 2026-12-09 – 12-11 | `0.712–0.724` | Hybrid V2/V3 margin-gated `E22` & CUDA base stabilization |
| 15–17 | 2026-12-12 | `0.733–0.734` | `0733` / `0734` multi-expert stack + GPT/GLM sibling pairs |
| 18–21 | 2026-12-13 | `0.718–0.722` | `Phase 1–3` initial unmasked Hungarian & meta-stack ablations |
| 22–27 | 2026-12-15 – 12-18 | `0.737–0.744` | `Phase 1–3` calibrated stack refinements |
| 28–32 | 2026-12-20 | `0.714–0.754` | `Phase 4` Masked-Locked Sinkhorn + Multi-Scale Soft-Hungarian |
| 33–35 | 2026-12-22 | `0.733–0.757` | `Phase 5` V3 Masked-Locked + Atlas pair refinement |
| 36 | 2026-12-23 20:25 | `0.764` | `Step 4`: Multi-Threshold Consensus Hungarian + Upper-Bounded Sinkhorn |
| 37–38 | 2026-12-23 21:55 | **`0.768`** | **`Step 5`: Mutual-kNN Agglomerative + Test-Time Self-Training + Temp Alignment** |

---

## 5. Codebase & Test Suite Architecture

### 5.1 Core Source Modules (`src/`)
- `src/eda.py` — Length, vocabulary, punctuation & prompt-group distributions.
- `src/features.py`, `src/stylometric_features.py`, `src/advanced_features.py` — TF-IDF, `69` stylometric/typographic features, scaling & `TruncatedSVD`.
- `src/validate.py` — `StratifiedGroupKFold(5)`, `verify_zero_leakage()`, balanced accuracy & macro F1 evaluators.
- `src/train.py`, `src/run_stage3.py`, `src/run_stage4.py` — Baselines `E01–E04`, Stage 3 (`E05–E08`), Stage 4 LOFO (`E09–E11`, `Ens1`).
- `src/run_stage6_forensic.py`, `src/run_stage6_open_pool.py` — Dual-SVC & native PyTorch CUDA Sparse CSR (`E19`) on `238k` Open Pool.
- `src/phase1_postprocess.py`, `phase2_stacking.py`, `phase3_ensemble.py`, `phase4_clean_v3.py` — Sinkhorn, prompt clustering, sibling residuals, HGB/LR meta-stacking & masked-locked calibration.
- `src/step2_cluster_upgrade.py`, `step4_consensus_cluster.py`, `step5_mutual_knn_selftrain.py` — Multi-view similarity, consensus Hungarian, bounded Sinkhorn, mutual-kNN splitting & self-training.
- `src/transformer/` — `dataset.py`, `models.py`, `stylefusion.py`, `train_e15.py`, `train_e16.py`, `train_e17.py`.

### 5.2 Automated Verification (`tests/`)
Run the complete unit test suite (`10` test modules covering leakage, features, transformers, calibration, clustering, and self-training):
```bash
python -m pytest tests/
```

---

## 6. Key Engineering Lessons & Post-Mortem

1. **Data Volume + Domain Weighting > Small Encoders:** On `2,699` samples, `DistilBERT`/`DeBERTa-v3` (`20–23%`) underperformed TF-IDF + stylometry (`37.97%`), whereas adding `238k` clean Open Pool passages + `Qwen2.5-3B` QLoRA + `ModernBERT-Large 1024` unlocked `53–57%+` standalone CV.
2. **Native GPU Sparse Math Eliminates CPU Bottlenecks:** Switching `241k × 110k` TF-IDF training from CPU `LinearSVC` (~20 min/fold) to `torch.sparse.mm` reduced epoch time to ~12 seconds under `<1.1 GB` VRAM and `<72°C`.
3. **Mask-Locking Prevents Calibration Drift:** High-precision classes (`glm-5.3*`, `gpt-5.5/5.6*`) suffer when forced into global Sinkhorn or unmasked Hungarian assignment. Locking them before calibrating unlocked clusters produced a clean `0.734 → 0.757` jump.
4. **Mutual-kNN Eliminates Cluster Chaining:** Single-threshold connected components merge unrelated prompts into oversized chains. Mutual-kNN (`k=20`) + Average-Linkage Agglomerative splitting + Consensus Hungarian drove the final push to **`0.768`**.
