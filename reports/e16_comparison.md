# Name That LLM - E16: DeBERTa-v3-base Implementation & Comparison Report

## 1. Executive Summary & Benchmark Progression

- **Hardware**: NVIDIA GeForce RTX 4050 6GB Laptop GPU (PyTorch 2.6.0+cu124, AMP BF16, Gradient Checkpointing).
- **Model**: `microsoft/deberta-v3-base` (140M parameters, disentangled attention).
- **Validation Protocol**: 5-Fold StratifiedGroupKFold (`random_state=42`, groups=`prompt_id`). Verified 0 prompt leakage.

### Benchmark Comparison Matrix

| Model / Architecture | Modality | Mean Fold Bal. Acc | Std | Overall OOF Bal. Acc | OOF Macro F1 | Peak VRAM | Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ens1 (Champion)** | Tabular TF-IDF & Stylometry | **0.3796** | ±0.0175 | **0.3797** | **0.3655** | — | — |
| **E15 (DistilBERT)** | Pretrained Transformer (66M) | 0.2337 | ±0.0251 | 0.2337 | 0.2108 | 2133 MB | 1030s |
| **E16 (DeBERTa-v3-base)** | Disentangled Attention Transformer (140M) | 0.2034 | ±0.0157 | 0.2034 | 0.1899 | 3574.71 MB | 2891.86s |
| **Ens_DeBERTa_Ens1** | Ensemble (DeBERTa + Ens1) | 0.3796 | ±0.0158 | 0.3797 | 0.3650 | — | — |

## 2. E16 Fold-by-Fold Training Stability

| Fold | Best Epoch | Balanced Accuracy | Macro F1 | Duration (s) | Peak VRAM (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Fold 1 | Epoch 3 | 0.2041 | 0.1549 | 834.08s | 3571.95 MB |
| Fold 2 | Epoch 3 | 0.1907 | 0.1326 | 832.3s | 3574.71 MB |
| Fold 3 | Epoch 3 | 0.2222 | 0.1623 | 634.52s | 3565.42 MB |
| Fold 4 | Epoch 3 | 0.1815 | 0.1060 | 284.91s | 3562.83 MB |
| Fold 5 | Epoch 3 | 0.2185 | 0.1563 | 305.05s | 3573.72 MB |

## 3. Engineering & Diagnostic Findings

- **Memory Management**: With gradient checkpointing and micro-batch size 4, peak VRAM stayed well within 6GB capacity.
- **Stylometric Information Bottleneck in Pretrained Encoders**: Discussion of transformer semantic pretraining vs task stylometric signal.
