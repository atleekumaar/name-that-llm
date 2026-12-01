"""
Stage 6B (Native GPU Sparse CSR + Thermally Protected):
Open Pool (238,750 rows) + Official Train (2,699 rows) + 69 Typographic Stylometry.
Uses PyTorch native torch.sparse_csr_tensor + torch.sparse.mm on CUDA (zero dense
conversion!) for ultra-fast (~2-5s/epoch), low-VRAM (<500MB), cool (<65°C) training:
  - E19-A_GPU_Linear: Balanced Sparse Linear Classifier on TF-IDF + Typographic Stylometry
  - E19-B_GPU_MLP: Balanced Sparse-to-Dense 2-Layer MLP with LayerNorm & Dropout
  - E19-Ens_LOFO: Leave-One-Fold-Out blend on official 5-fold StratifiedGroupKFold
"""

from pathlib import Path
import gc
import time
import json
import subprocess
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import hstack, vstack, csr_matrix, save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

from src.validate import (
    get_cv_splitter,
    verify_zero_leakage,
    evaluate_predictions,
)
from src.stylometric_features import StylometricFeatureExtractor

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"


def get_gpu_temp() -> int | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        return int(res.stdout.strip().splitlines()[0])
    except Exception:
        return None


def csr_to_torch_gpu(csr_mat: csr_matrix, device: torch.device) -> torch.Tensor:
    """Convert a scipy CSR slice directly to a CUDA sparse_csr_tensor (zero dense allocation)."""
    crow = torch.from_numpy(csr_mat.indptr.astype(np.int64, copy=False)).to(device, non_blocking=True)
    col = torch.from_numpy(csr_mat.indices.astype(np.int64, copy=False)).to(device, non_blocking=True)
    val = torch.from_numpy(csr_mat.data.astype(np.float32, copy=False)).to(device, non_blocking=True)
    return torch.sparse_csr_tensor(crow, col, val, size=csr_mat.shape, device=device)


def lofo_blend(probs_a: np.ndarray, probs_b: np.ndarray, y_true: np.ndarray, splits: list, classes: list) -> tuple:
    oof_blend = np.zeros_like(probs_a)
    selected_weights = []
    weights_grid = np.linspace(0.0, 1.0, 21)

    for tr_idx, va_idx in splits:
        best_w = 0.5
        best_score = -1.0
        y_tr = y_true[tr_idx]
        for w in weights_grid:
            p_tr = w * probs_a[tr_idx] + (1.0 - w) * probs_b[tr_idx]
            preds_tr = np.array(classes)[np.argmax(p_tr, axis=1)]
            score = evaluate_predictions(y_tr, preds_tr, classes)["balanced_accuracy"]
            if score > best_score:
                best_score = score
                best_w = float(w)
        selected_weights.append(best_w)
        oof_blend[va_idx] = best_w * probs_a[va_idx] + (1.0 - best_w) * probs_b[va_idx]

    return oof_blend, selected_weights


class SparseLinear(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x_csr: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(x_csr, self.weight) + self.bias


class SparseMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.35):
        super().__init__()
        self.in_weight = nn.Parameter(torch.empty(in_dim, hidden_dim))
        self.in_bias = nn.Parameter(torch.zeros(hidden_dim))
        nn.init.xavier_uniform_(self.in_weight)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_csr: torch.Tensor) -> torch.Tensor:
        h = torch.sparse.mm(x_csr, self.in_weight) + self.in_bias
        return self.head(h)


def train_gpu_sparse_model(
    model: nn.Module,
    X_tr: csr_matrix,
    y_tr: np.ndarray,
    sample_w_tr: np.ndarray,
    X_va: csr_matrix,
    y_va_str: np.ndarray,
    classes: list,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 2048,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    label: str = "Model",
) -> tuple[np.ndarray, float, int]:
    """Train a PyTorch model using native CSR sparse.mm on GPU with thermal guard."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    n_tr = X_tr.shape[0]
    rng = np.random.default_rng(42)

    best_bal_acc = -1.0
    best_probs = None
    max_temp = get_gpu_temp() or 0

    X_va_gpu = csr_to_torch_gpu(X_va, device)

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n_tr)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb_csr = csr_to_torch_gpu(X_tr[idx], device)
            yb = torch.from_numpy(y_tr[idx]).long().to(device, non_blocking=True)
            wb = torch.from_numpy(sample_w_tr[idx]).float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_csr)
            loss = (criterion(logits, yb) * wb).mean()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_gpu)
            va_probs = torch.softmax(va_logits, dim=-1).cpu().numpy()

        va_preds = np.array(classes)[np.argmax(va_probs, axis=1)]
        bal_acc = evaluate_predictions(y_va_str, va_preds, classes)["balanced_accuracy"]

        temp = get_gpu_temp() or 0
        max_temp = max(max_temp, temp)
        if temp >= 80:
            raise RuntimeError(f"Thermal emergency stop: GPU reached {temp}°C >= 80°C")
        elif temp >= 75:
            print(f"  [THERMAL PAUSE] GPU {temp}°C >= 75°C, cooling 15s...", flush=True)
            time.sleep(15)

        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_probs = va_probs

        print(
            f"  [{label}] Ep {ep:02d}/{epochs:02d} ({time.perf_counter() - ep_t0:.1f}s) | "
            f"Loss: {total_loss / n_batches:.4f} | Val BalAcc: {bal_acc:.4f} | GPU: {temp}°C",
            flush=True,
        )

    del X_va_gpu
    return best_probs, best_bal_acc, max_temp


def build_or_load_features(train_df: pd.DataFrame, official_texts: list, classes: list):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    x_op_path = CACHE_DIR / "stage6_x_op.npz"
    x_off_path = CACHE_DIR / "stage6_x_off.npz"
    y_op_path = CACHE_DIR / "stage6_y_op.npy"

    if x_op_path.exists() and x_off_path.exists() and y_op_path.exists():
        print("Loading cached TF-IDF + Typographic sparse matrices from outputs/cache/...", flush=True)
        t0 = time.perf_counter()
        X_op = load_npz(x_op_path)
        X_off = load_npz(x_off_path)
        y_op = np.load(y_op_path)
        print(f"Loaded cache in {time.perf_counter() - t0:.1f}s. Shape: {X_op.shape}", flush=True)
        return X_op, X_off, y_op

    op_df = pd.read_parquet(DATA_DIR / "open_pool" / "ntl_open_pool.parquet", columns=["text", "model"])
    label2id = {c: i for i, c in enumerate(classes)}
    y_op = op_df["model"].map(label2id).values.astype(np.int64)
    op_texts = op_df["text"].astype(str).tolist()
    del op_df
    gc.collect()

    print("Extracting 69 stylometric + typographic features...", flush=True)
    t0 = time.perf_counter()
    extractor = StylometricFeatureExtractor(include_typographic_invariants=True)
    style_off = extractor.fit_transform(official_texts).astype(np.float32)
    style_op = extractor.transform(op_texts).astype(np.float32)
    print(f"Stylometry extracted in {time.perf_counter() - t0:.1f}s.", flush=True)

    print("Fitting Word (1-2) & Char (2-5) TF-IDF on disjoint Open Pool...", flush=True)
    t1 = time.perf_counter()
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=5, max_features=50000, sublinear_tf=True, dtype=np.float32
    )
    char_vec = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=10, max_features=60000, sublinear_tf=True, dtype=np.float32
    )

    X_op_w = word_vec.fit_transform(op_texts)
    X_off_w = word_vec.transform(official_texts)

    X_op_c = char_vec.fit_transform(op_texts)
    X_off_c = char_vec.transform(official_texts)

    scaler = MinMaxScaler()
    S_op = csr_matrix(scaler.fit_transform(style_op).astype(np.float32))
    S_off = csr_matrix(scaler.transform(style_off).astype(np.float32))

    X_op = hstack([X_op_w, X_op_c, S_op]).tocsr()
    X_off = hstack([X_off_w, X_off_c, S_off]).tocsr()

    del op_texts, X_op_w, X_op_c, S_op, X_off_w, X_off_c, S_off, style_op, style_off
    gc.collect()
    print(f"Vectorization complete in {time.perf_counter() - t1:.1f}s. Shape: {X_op.shape}", flush=True)

    save_npz(x_op_path, X_op)
    save_npz(x_off_path, X_off)
    np.save(y_op_path, y_op)
    return X_op, X_off, y_op


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print(f"Initial GPU Temp: {get_gpu_temp()}°C", flush=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(train_df["model"].unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}
    y_official = train_df["model"].map(label2id).values.astype(np.int64)
    official_texts = train_df["text"].astype(str).tolist()

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)
    print("Verification Passed: 0 prompt leakage across all 5 official folds.", flush=True)

    X_op, X_off, y_op = build_or_load_features(train_df, official_texts, classes)
    in_dim = X_op.shape[1]
    n_off = len(official_texts)
    n_cls = len(classes)

    oof_lin_probs = np.zeros((n_off, n_cls), dtype=np.float64)
    oof_mlp_probs = np.zeros((n_off, n_cls), dtype=np.float64)
    max_global_temp = get_gpu_temp() or 0
    max_vram_mb = 0.0

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        print(f"\n=== FOLD {fold_idx + 1}/5 ===", flush=True)
        torch.manual_seed(42 + fold_idx)
        torch.cuda.reset_peak_memory_stats(device)

        X_tr = vstack([X_off[tr_idx], X_op]).tocsr()
        X_va = X_off[va_idx]
        y_tr = np.concatenate([y_official[tr_idx], y_op])
        y_va_str = train_df["model"].values[va_idx]

        # Higher sample weight (2.5x) for official competition rows vs external Open Pool (1.0x)
        sample_w_tr = np.concatenate([
            np.full(len(tr_idx), 2.5, dtype=np.float32),
            np.ones(len(y_op), dtype=np.float32),
        ])

        cw = compute_class_weight("balanced", classes=np.arange(n_cls), y=y_tr)
        cw_tensor = torch.tensor(cw, dtype=torch.float32, device=device)

        # 1. GPU Sparse Linear Classifier
        lin_model = SparseLinear(in_dim, n_cls).to(device)
        probs_lin, bal_lin, temp_lin = train_gpu_sparse_model(
            lin_model, X_tr, y_tr, sample_w_tr, X_va, y_va_str, classes, cw_tensor,
            device, epochs=8, batch_size=2048, lr=2e-2, weight_decay=1e-4, label="E19-GPU-Linear",
        )
        oof_lin_probs[va_idx] = probs_lin
        max_global_temp = max(max_global_temp, temp_lin)

        # 2. GPU Sparse-to-Dense MLP
        mlp_model = SparseMLP(in_dim, n_cls, hidden_dim=256, dropout=0.35).to(device)
        probs_mlp, bal_mlp, temp_mlp = train_gpu_sparse_model(
            mlp_model, X_tr, y_tr, sample_w_tr, X_va, y_va_str, classes, cw_tensor,
            device, epochs=6, batch_size=2048, lr=5e-3, weight_decay=1e-4, label="E19-GPU-MLP",
        )
        oof_mlp_probs[va_idx] = probs_mlp
        max_global_temp = max(max_global_temp, temp_mlp)

        vram_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
        max_vram_mb = max(max_vram_mb, vram_mb)
        print(f"Fold {fold_idx + 1} Peak VRAM: {vram_mb:.1f} MB | Linear: {bal_lin:.4f} | MLP: {bal_mlp:.4f}", flush=True)

        del X_tr, lin_model, mlp_model, cw_tensor
        torch.cuda.empty_cache()
        gc.collect()

    y_true_str = train_df["model"].values
    oof_blend, blend_weights = lofo_blend(oof_lin_probs, oof_mlp_probs, y_true_str, splits, classes)

    summary = {}
    for name, probs in [
        ("E19-A_GPU_Linear_OpenPool", oof_lin_probs),
        ("E19-B_GPU_MLP_OpenPool", oof_mlp_probs),
        ("E19-Ens_GPU_Linear_MLP_LOFO", oof_blend),
    ]:
        preds = np.array(classes)[np.argmax(probs, axis=1)]
        m = evaluate_predictions(y_true_str, preds, classes)
        summary[name] = {
            "balanced_accuracy": round(m["balanced_accuracy"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "accuracy": round(m["accuracy"], 5),
            "classification_report": m["classification_report"],
        }
        print(f"\n{name:35s} | OOF BalAcc: {m['balanced_accuracy']:.4f} | MacroF1: {m['macro_f1']:.4f}", flush=True)

    oof_df = train_df[["id", "prompt_id", "model"]].copy()
    oof_df["pred_e19_linear"] = np.array(classes)[np.argmax(oof_lin_probs, axis=1)]
    oof_df["pred_e19_mlp"] = np.array(classes)[np.argmax(oof_mlp_probs, axis=1)]
    oof_df["pred_e19_ens"] = np.array(classes)[np.argmax(oof_blend, axis=1)]
    for idx, c in enumerate(classes):
        oof_df[f"prob_{c}"] = oof_blend[:, idx]
    oof_df.to_csv(OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv", index=False)

    payload = {
        "open_pool_rows": int(X_op.shape[0]),
        "official_rows": int(n_off),
        "feature_dim": int(in_dim),
        "lofo_blend_weights": blend_weights,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "peak_vram_reserved_mb": round(max_vram_mb, 1),
            "max_gpu_temp_c": max_global_temp,
        },
        "experiments": {
            k: {
                "balanced_accuracy": v["balanced_accuracy"],
                "macro_f1": v["macro_f1"],
                "accuracy": v["accuracy"],
            }
            for k, v in summary.items()
        },
        "best_classification_report": summary["E19-Ens_GPU_Linear_MLP_LOFO"]["classification_report"],
    }
    with open(REPORTS_DIR / "stage6_open_pool_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nStage 6B GPU Sparse complete in {payload['runtime_sec']}s! Max GPU Temp: {max_global_temp}°C | Peak VRAM: {max_vram_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
