"""
E17: StyleFusion Training Pipeline with Strict Laptop Thermal Protection.
E17-A1: Frozen DistilBERT + Stylometric Fusion Head (Fold 1 Pilot).
"""

from pathlib import Path
import os
import sys
import gc
import time
import json
import subprocess
import psutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.preprocessing import MinMaxScaler

from src.validate import (
    get_cv_splitter,
    verify_zero_leakage,
    evaluate_predictions,
)
from src.stylometric_features import StylometricFeatureExtractor
from src.transformer.stylefusion import (
    StyleFusionDataset,
    StyleFusionCollator,
    DistilBertStyleFusionModel,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints" / "e17_stylefusion"


def get_hardware_telemetry():
    """Reads real-time GPU and CPU hardware metrics."""
    telemetry = {
        "gpu_temp_c": None,
        "gpu_util_pct": None,
        "gpu_mem_used_mb": None,
        "gpu_mem_total_mb": None,
        "cpu_util_pct": psutil.cpu_percent(interval=0.1),
        "ram_used_mb": round(psutil.virtual_memory().used / (1024**2), 1),
        "ram_util_pct": psutil.virtual_memory().percent,
    }

    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parts = [p.strip() for p in res.stdout.strip().split(",")]
        if len(parts) >= 4:
            telemetry["gpu_temp_c"] = int(parts[0])
            telemetry["gpu_util_pct"] = int(parts[1])
            telemetry["gpu_mem_used_mb"] = int(parts[2])
            telemetry["gpu_mem_total_mb"] = int(parts[3])
    except Exception as e:
        telemetry["gpu_query_error"] = str(e)

    return telemetry


def train_epoch(model, loader, optimizer, scaler, scheduler, device, grad_accum_steps=4):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        style_features = batch["style_features"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                style_features=style_features,
                labels=labels,
            )
            loss = outputs["loss"] / grad_accum_steps

        scaler.scale(loss).backward()

        if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item() * grad_accum_steps

    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate_model(model, loader, device, classes):
    model.eval()
    all_preds = []
    all_probs = []
    all_targets = []
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        style_features = batch["style_features"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                style_features=style_features,
                labels=labels,
            )
            loss = outputs["loss"]

        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=-1)

        total_loss += loss.item()
        all_probs.append(probs)
        all_preds.extend(preds)
        all_targets.extend(labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader))
    probs_matrix = np.vstack(all_probs)
    pred_classes = np.array(classes)[all_preds]
    true_classes = np.array(classes)[all_targets]

    eval_dict = evaluate_predictions(true_classes, pred_classes, classes)
    eval_dict["loss"] = round(avg_loss, 4)
    return eval_dict, probs_matrix, pred_classes


def run_e17_a1_pilot(epochs: int = 5, lr: float = 2e-4):
    """
    E17-A1: Frozen DistilBERT + Stylometric Fusion Head (Fold 1 Pilot).
    Runs strictly on Fold 1 with low-thermal laptop protection.
    """
    print("\n" + "=" * 70)
    print("STARTING E17-A1 PILOT: FROZEN DistilBERT + STYLEFUSION (FOLD 1 ONLY)")
    print("LAPTOP THERMAL PROTECTION MODE ACTIVE")
    print("=" * 70)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    initial_telemetry = get_hardware_telemetry()
    print(f"Initial Telemetry: GPU Temp = {initial_telemetry['gpu_temp_c']}°C, "
          f"RAM = {initial_telemetry['ram_used_mb']}MB ({initial_telemetry['ram_util_pct']}%), "
          f"CPU = {initial_telemetry['cpu_util_pct']}%")

    if initial_telemetry["gpu_temp_c"] is not None and initial_telemetry["gpu_temp_c"] >= 75:
        raise RuntimeError(f"GPU temperature is too high to begin ({initial_telemetry['gpu_temp_c']}°C). Cooling required.")

    # 1. Load Data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(train_df["model"].unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for i, c in enumerate(classes)}
    train_df["label"] = train_df["model"].map(label2id)

    # 2. Extract Stylometric features
    print("Extracting 47 stylometric features...")
    extractor = StylometricFeatureExtractor()
    raw_style_features = extractor.transform(train_df["text"].tolist())

    # 3. StratifiedGroupKFold splits
    cv = get_cv_splitter(n_splits=5, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    # Select Fold 1 only (pilot)
    train_idx, val_idx = splits[0]
    fold_train_df = train_df.iloc[train_idx].reset_index(drop=True)
    fold_val_df = train_df.iloc[val_idx].reset_index(drop=True)

    print(f"Fold 1: {len(fold_train_df)} train samples, {len(fold_val_df)} val samples.")

    # Fold-safe scaling of stylometric features
    scaler = MinMaxScaler()
    fold_train_style = scaler.fit_transform(raw_style_features[train_idx])
    fold_val_style = scaler.transform(raw_style_features[val_idx])

    # 4. Tokenizer & Datasets
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_dataset = StyleFusionDataset(
        texts=fold_train_df["text"].tolist(),
        stylometric_features=fold_train_style,
        labels=fold_train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=256,
    )
    val_dataset = StyleFusionDataset(
        texts=fold_val_df["text"].tolist(),
        stylometric_features=fold_val_style,
        labels=fold_val_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=256,
    )

    collator = StyleFusionCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=2,  # Micro batch size 2
        shuffle=True,
        collate_fn=collator,
        num_workers=0,  # Single-process data loading for low CPU/thermal impact
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    # 5. Model Initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing DistilBertStyleFusionModel on {device} ({torch.cuda.get_device_name(0)})...")
    model = DistilBertStyleFusionModel(
        model_name="distilbert-base-uncased",
        num_classes=len(classes),
        num_style_features=raw_style_features.shape[1],
        freeze_backbone=True,
        dropout_rate=0.2,
        hidden_fusion_dim=256,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,} | Trainable Head Parameters: {total_trainable:,} (Backbone Frozen: True)")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    grad_accum_steps = 4
    total_steps = (len(train_loader) // grad_accum_steps) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    grad_scaler = torch.amp.GradScaler("cuda")

    # 6. Training Loop with Thermal Monitoring
    best_balanced_acc = 0.0
    best_epoch = 0
    history = []
    max_observed_temp = initial_telemetry["gpu_temp_c"] or 0
    max_observed_vram_mb = 0

    start_time = time.time()
    checkpoint_path = CHECKPOINTS_DIR / "e17_a1_fold1_best.pt"

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=grad_scaler,
            scheduler=scheduler,
            device=device,
            grad_accum_steps=grad_accum_steps,
        )

        eval_dict, probs, preds = evaluate_model(
            model=model,
            loader=val_loader,
            device=device,
            classes=classes,
        )

        epoch_duration = time.time() - epoch_start
        telemetry = get_hardware_telemetry()
        current_temp = telemetry["gpu_temp_c"] or 0
        max_observed_temp = max(max_observed_temp, current_temp)

        vram_alloc = torch.cuda.memory_allocated(device) / (1024**2)
        vram_res = torch.cuda.memory_reserved(device) / (1024**2)
        max_observed_vram_mb = max(max_observed_vram_mb, vram_res)

        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_duration:.1f}s] - "
              f"Train Loss: {train_loss:.4f} | Val Loss: {eval_dict['loss']:.4f} | "
              f"Val BalAcc: {eval_dict['balanced_accuracy']:.4f} | Val F1: {eval_dict['macro_f1']:.4f} | "
              f"GPU Temp: {current_temp}°C | Peak VRAM: {vram_res:.1f}MB")

        # Laptop Thermal Policy Checks
        if current_temp >= 80:
            print(f"CRITICAL THERMAL ALERT: GPU temperature reached {current_temp}°C >= 80°C! Terminating immediately.")
            break
        elif current_temp >= 75:
            print(f"THERMAL WARNING: GPU temp {current_temp}°C >= 75°C. Cooling pause (10s)...")
            time.sleep(10)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": eval_dict["loss"],
            "balanced_accuracy": eval_dict["balanced_accuracy"],
            "macro_f1": eval_dict["macro_f1"],
            "accuracy": eval_dict["accuracy"],
            "duration_sec": round(epoch_duration, 1),
            "gpu_temp_c": current_temp,
            "vram_allocated_mb": round(vram_alloc, 1),
            "vram_reserved_mb": round(vram_res, 1),
            "cpu_util_pct": telemetry["cpu_util_pct"],
            "ram_used_mb": telemetry["ram_used_mb"],
        }
        history.append(epoch_record)

        # Atomic checkpoint saving
        if eval_dict["balanced_accuracy"] > best_balanced_acc:
            best_balanced_acc = eval_dict["balanced_accuracy"]
            best_epoch = epoch
            temp_ckpt = CHECKPOINTS_DIR / "temp_ckpt.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "balanced_accuracy": best_balanced_acc,
                "classes": classes,
                "label2id": label2id,
                "eval_dict": eval_dict,
                "history": history,
            }, temp_ckpt)
            os.replace(temp_ckpt, checkpoint_path)

            # Save fold 1 predictions
            fold1_pred_df = fold_val_df[["id", "prompt_id", "model"]].copy()
            fold1_pred_df["pred_model"] = preds
            for c_idx, c_name in enumerate(classes):
                fold1_pred_df[f"prob_{c_name}"] = probs[:, c_idx]
            fold1_pred_df.to_csv(OUTPUTS_DIR / "e17_a1_fold1_val_predictions.csv", index=False)

    total_duration = time.time() - start_time
    final_telemetry = get_hardware_telemetry()

    # Load best checkpoint eval metrics
    best_checkpoint = torch.load(checkpoint_path, map_location="cpu")
    best_eval = best_checkpoint["eval_dict"]

    result_payload = {
        "experiment_id": "E17-A1",
        "description": "Frozen DistilBERT + Stylometric Fusion Head (Fold 1 Pilot)",
        "model_name": "distilbert-base-uncased",
        "freeze_backbone": True,
        "fold": 1,
        "hyperparameters": {
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 8,
            "max_sequence_length": 256,
            "precision": "FP16 Mixed Precision",
            "optimizer": "AdamW",
            "learning_rate": lr,
            "num_epochs": epochs,
            "num_workers": 0,
        },
        "hardware_report": {
            "gpu_name": torch.cuda.get_device_name(0),
            "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            "peak_vram_reserved_mb": round(max_observed_vram_mb, 1),
            "initial_gpu_temp_c": initial_telemetry["gpu_temp_c"],
            "max_observed_gpu_temp_c": max_observed_temp,
            "final_gpu_temp_c": final_telemetry["gpu_temp_c"],
            "cpu_util_pct": final_telemetry["cpu_util_pct"],
            "ram_used_mb": final_telemetry["ram_used_mb"],
        },
        "runtime": {
            "total_duration_sec": round(total_duration, 1),
            "avg_epoch_duration_sec": round(total_duration / epochs, 1),
            "best_epoch": best_epoch,
        },
        "best_metrics": best_eval,
        "history": history,
    }

    report_path = REPORTS_DIR / "stage5_e17_a1_pilot.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    # Clean release of GPU memory
    del model, optimizer, train_loader, val_loader
    torch.cuda.empty_cache()
    gc.collect()

    print("\n" + "=" * 70)
    print("E17-A1 PILOT EXECUTION FINISHED SUCCESSFULLY")
    print(f"Best Fold 1 Balanced Accuracy: {best_eval['balanced_accuracy']:.4f} (Epoch {best_epoch})")
    print(f"Peak VRAM Reserved: {result_payload['hardware_report']['peak_vram_reserved_mb']} MB")
    print(f"Max GPU Temperature: {max_observed_temp}°C")
    print(f"Artifacts saved to: {checkpoint_path} and {report_path}")
    print("=" * 70)

    return result_payload


def run_e17_a2_full_cv(epochs: int = 5, lr: float = 2e-4):
    """
    E17-A2: Frozen DistilBERT + Stylometric Fusion Head (Full 5-Fold Evaluation).
    Runs strictly across all 5 StratifiedGroupKFold splits with low-thermal laptop protection.
    """
    print("\n" + "=" * 70)
    print("STARTING E17-A2: FROZEN DistilBERT + STYLEFUSION (FULL 5-FOLD CV)")
    print("LAPTOP THERMAL PROTECTION MODE ACTIVE")
    print("=" * 70)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    initial_telemetry = get_hardware_telemetry()
    print(f"Initial Telemetry: GPU Temp = {initial_telemetry['gpu_temp_c']}°C, "
          f"RAM = {initial_telemetry['ram_used_mb']}MB ({initial_telemetry['ram_util_pct']}%), "
          f"CPU = {initial_telemetry['cpu_util_pct']}%")

    if initial_telemetry["gpu_temp_c"] is not None and initial_telemetry["gpu_temp_c"] >= 75:
        raise RuntimeError(f"GPU temperature is too high to begin ({initial_telemetry['gpu_temp_c']}°C). Cooling required.")

    # 1. Load Data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(train_df["model"].unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for i, c in enumerate(classes)}
    train_df["label"] = train_df["model"].map(label2id)

    # 2. Extract Stylometric features
    print("Extracting 47 stylometric features...")
    extractor = StylometricFeatureExtractor()
    raw_style_features = extractor.transform(train_df["text"].tolist())

    # 3. StratifiedGroupKFold splits
    cv = get_cv_splitter(n_splits=5, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)
    print("Verification Passed: 0 prompt leakage across all 5 folds.")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    collator = StyleFusionCollator(pad_token_id=tokenizer.pad_token_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    oof_probs = np.zeros((len(train_df), len(classes)), dtype=np.float32)
    oof_preds = np.empty(len(train_df), dtype=object)
    fold_metrics = []
    overall_start = time.time()
    max_global_temp = initial_telemetry["gpu_temp_c"] or 0
    max_global_vram_mb = 0

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        fold_num = fold_idx + 1
        print(f"\n{'='*30} FOLD {fold_num}/5 {'='*30}")

        fold_start = time.time()
        fold_train_df = train_df.iloc[train_idx].reset_index(drop=True)
        fold_val_df = train_df.iloc[val_idx].reset_index(drop=True)

        # Fold-safe scaling of stylometric features
        scaler = MinMaxScaler()
        fold_train_style = scaler.fit_transform(raw_style_features[train_idx])
        fold_val_style = scaler.transform(raw_style_features[val_idx])

        train_dataset = StyleFusionDataset(
            texts=fold_train_df["text"].tolist(),
            stylometric_features=fold_train_style,
            labels=fold_train_df["label"].tolist(),
            tokenizer=tokenizer,
            max_length=256,
        )
        val_dataset = StyleFusionDataset(
            texts=fold_val_df["text"].tolist(),
            stylometric_features=fold_val_style,
            labels=fold_val_df["label"].tolist(),
            tokenizer=tokenizer,
            max_length=256,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=2,
            shuffle=True,
            collate_fn=collator,
            num_workers=0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=4,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )

        # Initialize fresh model for fold
        model = DistilBertStyleFusionModel(
            model_name="distilbert-base-uncased",
            num_classes=len(classes),
            num_style_features=raw_style_features.shape[1],
            freeze_backbone=True,
            dropout_rate=0.2,
            hidden_fusion_dim=256,
        ).to(device)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
        grad_accum_steps = 4
        total_steps = (len(train_loader) // grad_accum_steps) * epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps,
        )
        grad_scaler = torch.amp.GradScaler("cuda")

        best_val_bal_acc = 0.0
        best_epoch = 1
        best_probs = None
        best_preds = None
        best_eval = None
        checkpoint_path = CHECKPOINTS_DIR / f"e17_a2_fold_{fold_num}.pt"

        for epoch in range(1, epochs + 1):
            ep_start = time.time()

            train_loss = train_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=grad_scaler,
                scheduler=scheduler,
                device=device,
                grad_accum_steps=grad_accum_steps,
            )

            eval_dict, probs, preds = evaluate_model(
                model=model,
                loader=val_loader,
                device=device,
                classes=classes,
            )

            ep_duration = time.time() - ep_start
            telemetry = get_hardware_telemetry()
            cur_temp = telemetry["gpu_temp_c"] or 0
            max_global_temp = max(max_global_temp, cur_temp)

            vram_res = torch.cuda.memory_reserved(device) / (1024**2)
            max_global_vram_mb = max(max_global_vram_mb, vram_res)

            print(f"Fold {fold_num} Epoch {epoch:02d}/{epochs:02d} [{ep_duration:.1f}s] - "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {eval_dict['loss']:.4f} | "
                  f"Val BalAcc: {eval_dict['balanced_accuracy']:.4f} | Val F1: {eval_dict['macro_f1']:.4f} | "
                  f"GPU Temp: {cur_temp}°C | VRAM: {vram_res:.1f}MB")

            # Thermal Policy Checks
            if cur_temp >= 80:
                print(f"CRITICAL THERMAL ALERT: GPU temp {cur_temp}°C >= 80°C! Safe shutdown.")
                raise RuntimeError(f"Thermal emergency stop at Fold {fold_num} Epoch {epoch} ({cur_temp}°C)")
            elif cur_temp >= 75:
                print(f"THERMAL WARNING: GPU temp {cur_temp}°C >= 75°C. Cooling pause (15s)...")
                time.sleep(15)

            if eval_dict["balanced_accuracy"] > best_val_bal_acc:
                best_val_bal_acc = eval_dict["balanced_accuracy"]
                best_epoch = epoch
                best_probs = probs
                best_preds = preds
                best_eval = eval_dict

                temp_ckpt = CHECKPOINTS_DIR / f"temp_fold_{fold_num}.pt"
                torch.save({
                    "fold": fold_num,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "balanced_accuracy": best_val_bal_acc,
                    "classes": classes,
                    "eval_dict": eval_dict,
                }, temp_ckpt)
                os.replace(temp_ckpt, checkpoint_path)

        # Store OOF predictions
        oof_probs[val_idx] = best_probs
        oof_preds[val_idx] = best_preds
        fold_duration = time.time() - fold_start

        fold_record = {
            "fold": fold_num,
            "best_epoch": best_epoch,
            "val_balanced_accuracy": best_eval["balanced_accuracy"],
            "val_accuracy": best_eval["accuracy"],
            "val_macro_f1": best_eval["macro_f1"],
            "val_loss": best_eval["loss"],
            "duration_sec": round(fold_duration, 1),
            "peak_vram_mb": round(vram_res, 1),
            "max_gpu_temp_c": cur_temp,
        }
        fold_metrics.append(fold_record)
        print(f"Fold {fold_num} Complete in {fold_duration:.1f}s | Best BalAcc: {best_val_bal_acc:.4f} (Epoch {best_epoch})")

        # Clean release after each fold
        del model, optimizer, train_loader, val_loader, train_dataset, val_dataset
        torch.cuda.empty_cache()
        gc.collect()

    # 4. Overall OOF Evaluation
    overall_duration = time.time() - overall_start
    final_telemetry = get_hardware_telemetry()
    overall_eval = evaluate_predictions(train_df["model"].values, oof_preds, classes)

    fold_bal_accs = [m["val_balanced_accuracy"] for m in fold_metrics]
    mean_bal_acc = float(np.mean(fold_bal_accs))
    std_bal_acc = float(np.std(fold_bal_accs))

    print("\n" + "=" * 70)
    print("E17-A2 FULL 5-FOLD EVALUATION COMPLETE")
    print(f"Overall OOF Balanced Accuracy: {overall_eval['balanced_accuracy']:.4f}")
    print(f"Fold-wise Mean +/- Std: {mean_bal_acc:.4f} +/- {std_bal_acc:.4f}")
    print(f"Overall OOF Macro F1: {overall_eval['macro_f1']:.4f}")
    print(f"Overall OOF Accuracy: {overall_eval['accuracy']:.4f}")
    print(f"Total Runtime: {overall_duration:.1f}s | Max GPU Temp: {max_global_temp}°C | Peak VRAM: {max_global_vram_mb:.1f}MB")
    print("=" * 70)

    # 5. Save OOF Predictions
    oof_df = train_df[["id", "prompt_id", "model"]].copy()
    oof_df["pred_model"] = oof_preds
    for c_idx, c_name in enumerate(classes):
        oof_df[f"prob_{c_name}"] = oof_probs[:, c_idx]
    oof_path = OUTPUTS_DIR / "stage5_e17_a2_oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)

    # 6. Save Full Results JSON
    result_payload = {
        "experiment_id": "E17-A2",
        "description": "Frozen DistilBERT + Stylometric Fusion Head (Full 5-Fold Grouped CV)",
        "model_name": "distilbert-base-uncased",
        "freeze_backbone": True,
        "hyperparameters": {
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 8,
            "max_sequence_length": 256,
            "precision": "FP16 Mixed Precision",
            "optimizer": "AdamW",
            "learning_rate": lr,
            "num_epochs": epochs,
            "num_workers": 0,
        },
        "hardware_report": {
            "gpu_name": torch.cuda.get_device_name(0),
            "peak_vram_reserved_mb": round(max_global_vram_mb, 1),
            "initial_gpu_temp_c": initial_telemetry["gpu_temp_c"],
            "max_observed_gpu_temp_c": max_global_temp,
            "final_gpu_temp_c": final_telemetry["gpu_temp_c"],
            "cpu_util_pct": final_telemetry["cpu_util_pct"],
            "ram_used_mb": final_telemetry["ram_used_mb"],
        },
        "runtime": {
            "total_duration_sec": round(overall_duration, 1),
            "avg_fold_duration_sec": round(overall_duration / 5, 1),
        },
        "overall_oof_metrics": {
            "balanced_accuracy": overall_eval["balanced_accuracy"],
            "macro_f1": overall_eval["macro_f1"],
            "accuracy": overall_eval["accuracy"],
            "mean_fold_balanced_accuracy": round(mean_bal_acc, 5),
            "std_fold_balanced_accuracy": round(std_bal_acc, 5),
            "classification_report": overall_eval["classification_report"],
            "confusion_matrix": overall_eval["confusion_matrix"],
        },
        "fold_metrics": fold_metrics,
    }

    report_path = REPORTS_DIR / "stage5_e17_a2_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    print(f"Artifacts saved to {oof_path} and {report_path}")
    return result_payload


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="a2", choices=["a1", "a2"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    if args.exp == "a1":
        run_e17_a1_pilot(epochs=args.epochs, lr=args.lr)
    else:
        run_e17_a2_full_cv(epochs=args.epochs, lr=args.lr)

