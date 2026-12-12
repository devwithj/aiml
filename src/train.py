"""Training pipeline for the Pretrained ResNet18 Deepfake Audio Classifier.

Phase 5 (ResNet18 Model Training):
Implements two-stage transfer learning using PyTorch on CPU or CUDA GPU:
1. Loads ONLY the official ``train`` and ``validation`` splits from
   ``dataset/metadata.csv`` (never touches ``test`` / evaluation data).
2. Stage 1 (Head Warm-Up): Freezes the pretrained ResNet18 backbone and trains
   only the newly added ``nn.Linear(512, 2)`` classification layer.
3. Stage 2 (Fine-Tuning): Selectively unfreezes ``layer4`` + ``fc`` and
   fine-tunes with Adam at an initial learning rate of ``0.0001``.
4. Uses ``CrossEntropyLoss``, ``ReduceLROnPlateau`` LR scheduling, and
   ``EarlyStopping`` based on validation loss.
5. Saves the best checkpoint to ``models/best_resnet18.pth``, exports training
   history to ``results/training_history.csv`` & ``.json``, and plots training
   and validation loss/accuracy curves to ``results/``.
"""

import argparse
import ctypes
import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_loader import (
    CLASS_LABELS,
    DeepfakeAudioDataset,
    compute_class_weights_tensor,
    create_weighted_sampler,
    load_metadata_csv,
    safe_collate_fn,
)
from src.feature_extraction import SpectrogramConfig
from src.model import (
    CLASS_NAMES,
    DeepfakeResNet18,
    build_model,
    count_parameters,
    get_device,
    get_loss_function,
)
from src.preprocessing import AudioPreprocessConfig


@dataclass
class TrainingConfig:
    """Configurable hyperparameters for two-stage ResNet18 training."""

    metadata_csv: Path = Path("dataset/metadata.csv")
    checkpoint_path: Path = Path("models/best_resnet18.pth")
    results_dir: Path = Path("results")

    total_epochs: int = 20
    head_epochs: int = 5
    batch_size: Optional[int] = None  # Auto-selects 8 or 16 based on available RAM/GPU
    num_workers: int = 0

    head_lr: float = 1e-3
    finetune_lr: float = 1e-4
    weight_decay: float = 1e-4

    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4
    lr_scheduler_patience: int = 2
    lr_scheduler_factor: float = 0.5
    min_lr: float = 1e-6

    use_weighted_sampler: bool = True
    use_class_weights: bool = False
    seed: int = 42
    allow_short_epochs: bool = False

    def validate(self) -> None:
        if not self.allow_short_epochs and not (15 <= self.total_epochs <= 25):
            raise ValueError(
                f"total_epochs should be configured between 15 and 25; got {self.total_epochs}. "
                "(Pass allow_short_epochs=True only for automated smoke tests.)"
            )
        if not (1 <= self.head_epochs < self.total_epochs):
            raise ValueError(
                f"head_epochs ({self.head_epochs}) must be >= 1 and < total_epochs ({self.total_epochs})."
            )
        if self.batch_size is not None and self.batch_size not in (2, 4, 8, 16):
            raise ValueError(
                f"batch_size should be 8 or 16 for memory-safe training; got {self.batch_size}."
            )


class EarlyStopping:
    """Stop training when validation loss stops improving beyond min_delta."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update early stopping state and return True if val_loss improved."""
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def _get_available_system_ram_gb() -> Optional[float]:
    """Detect available system RAM in GB across Windows and POSIX platforms."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullAvailPhys / (1024**3)

        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (pages * page_size) / (1024**3)
    except Exception:
        return None
    return None


def select_batch_size(
    requested_batch_size: Optional[int],
    device: torch.device,
) -> int:
    """Choose batch size 8 or 16 based on available RAM/GPU memory."""
    if requested_batch_size is not None:
        return requested_batch_size

    if device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(device)
            vram_gb = props.total_memory / (1024**3)
            return 16 if vram_gb >= 6.0 else 8
        except Exception:
            return 8

    avail_ram_gb = _get_available_system_ram_gb()
    if avail_ram_gb is not None and avail_ram_gb >= 12.0:
        return 16
    return 8


def set_reproducibility(seed: int) -> None:
    """Set deterministic random seeds for CPU and CUDA where applicable."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_train_val_loaders(
    config: TrainingConfig,
    batch_size: int,
    device: torch.device,
    audio_config: AudioPreprocessConfig,
    spec_config: SpectrogramConfig,
) -> Tuple[DataLoader, DataLoader, Optional[torch.Tensor]]:
    """Load ONLY the official train and validation splits (never test/eval)."""
    train_df = load_metadata_csv(config.metadata_csv, split="train")
    val_df = load_metadata_csv(config.metadata_csv, split="validation")

    if train_df.empty or val_df.empty:
        raise RuntimeError(
            "Both 'train' and 'validation' splits must be non-empty in metadata CSV."
        )

    pin_memory = device.type == "cuda"

    train_dataset = DeepfakeAudioDataset(
        metadata_df=train_df,
        audio_config=audio_config,
        spec_config=spec_config,
        skip_corrupted=True,
    )
    val_dataset = DeepfakeAudioDataset(
        metadata_df=val_df,
        audio_config=audio_config,
        spec_config=spec_config,
        skip_corrupted=True,
    )

    if config.use_weighted_sampler:
        sampler = create_weighted_sampler(train_df)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            collate_fn=safe_collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            collate_fn=safe_collate_fn,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        collate_fn=safe_collate_fn,
    )

    class_weights = (
        compute_class_weights_tensor(train_df, device=device)
        if config.use_class_weights
        else None
    )

    return train_loader, val_loader, class_weights


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    """Run one training epoch and return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Train", leave=False):
        if images.numel() == 0:
            continue

        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_len = labels.size(0)
        running_loss += float(loss.item()) * batch_len
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_len

        del images, labels, logits, loss, preds

    if total == 0:
        raise RuntimeError("No valid training samples were processed in this epoch.")

    return {
        "loss": running_loss / total,
        "accuracy": correct / total,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model loss and accuracy on the validation split."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Val  ", leave=False):
        if images.numel() == 0:
            continue

        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        logits = model(images)
        loss = criterion(logits, labels)

        batch_len = labels.size(0)
        running_loss += float(loss.item()) * batch_len
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_len

        del images, labels, logits, loss, preds

    if total == 0:
        raise RuntimeError("No valid validation samples were processed in this epoch.")

    return {
        "loss": running_loss / total,
        "accuracy": correct / total,
    }


def save_checkpoint(
    checkpoint_path: Path,
    model: DeepfakeResNet18,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    best_val_acc: float,
    audio_config: AudioPreprocessConfig,
    spec_config: SpectrogramConfig,
) -> None:
    """Save the best ResNet18 checkpoint with full metadata for inference/evaluation."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": dict(CLASS_LABELS),
        "model_config": {
            "architecture": "resnet18",
            "num_classes": model.num_classes,
            "pretrained": model.pretrained,
            "strategy": model.strategy,
            "audio_config": asdict(audio_config),
            "spec_config": asdict(spec_config),
        },
    }
    torch.save(payload, checkpoint_path)


def save_training_history(
    history: List[Dict[str, object]],
    results_dir: Path,
) -> Tuple[Path, Path]:
    """Save training metrics history to CSV and JSON."""
    import pandas as pd

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "training_history.csv"
    json_path = results_dir / "training_history.json"

    pd.DataFrame(history).to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    return csv_path, json_path


def plot_training_curves(
    history: List[Dict[str, object]],
    results_dir: Path,
    head_epochs: int,
) -> Tuple[Path, Path]:
    """Generate and save separate loss and accuracy curve plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    train_acc = [float(row["train_acc"]) * 100.0 for row in history]
    val_acc = [float(row["val_acc"]) * 100.0 for row in history]

    # 1. Loss Curve
    loss_plot_path = results_dir / "training_loss_curve.png"
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5))
    ax_loss.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax_loss.plot(epochs, val_loss, marker="s", label="Validation Loss")
    if max(epochs) > head_epochs:
        ax_loss.axvline(
            x=head_epochs + 0.5,
            color="gray",
            linestyle="--",
            label="Unfreeze layer4 (Fine-Tuning Start)",
        )
    ax_loss.set_title("ResNet18 Training & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("CrossEntropy Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()
    plt.tight_layout()
    fig_loss.savefig(loss_plot_path, dpi=200)
    plt.close(fig_loss)

    # 2. Accuracy Curve
    acc_plot_path = results_dir / "training_accuracy_curve.png"
    fig_acc, ax_acc = plt.subplots(figsize=(9, 5))
    ax_acc.plot(epochs, train_acc, marker="o", label="Train Accuracy (%)")
    ax_acc.plot(epochs, val_acc, marker="s", label="Validation Accuracy (%)")
    if max(epochs) > head_epochs:
        ax_acc.axvline(
            x=head_epochs + 0.5,
            color="gray",
            linestyle="--",
            label="Unfreeze layer4 (Fine-Tuning Start)",
        )
    ax_acc.set_title("ResNet18 Training & Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 100)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()
    plt.tight_layout()
    fig_acc.savefig(acc_plot_path, dpi=200)
    plt.close(fig_acc)

    return loss_plot_path, acc_plot_path


def run_training(config: TrainingConfig) -> List[Dict[str, object]]:
    """Execute full two-stage ResNet18 training, validation, and artifact export."""
    config.validate()
    set_reproducibility(config.seed)

    device = get_device()
    batch_size = select_batch_size(config.batch_size, device)
    audio_config = AudioPreprocessConfig()
    spec_config = SpectrogramConfig()

    print(f"[INFO] Active compute device: {device}")
    print(f"[INFO] Selected batch size:   {batch_size}")

    train_loader, val_loader, class_weights = build_train_val_loaders(
        config=config,
        batch_size=batch_size,
        device=device,
        audio_config=audio_config,
        spec_config=spec_config,
    )
    print(
        f"[INFO] Train samples: {len(train_loader.dataset):,} | "
        f"Validation samples: {len(val_loader.dataset):,}"
    )

    criterion = get_loss_function(class_weights=class_weights, device=device)

    # Stage 1: Load pretrained ResNet18 with frozen backbone
    model = build_model(
        num_classes=2,
        pretrained=True,
        strategy="frozen_backbone",
        device=device,
    )
    stage1_counts = count_parameters(model)
    print(
        f"\n[STAGE 1] Training classification head (fc) for {config.head_epochs} epochs | "
        f"Trainable params: {stage1_counts['trainable']:,} / {stage1_counts['total']:,}"
    )

    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.head_lr,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_scheduler_factor,
        patience=config.lr_scheduler_patience,
        min_lr=config.min_lr,
    )

    early_stopper = EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    history: List[Dict[str, object]] = []

    for epoch in range(1, config.total_epochs + 1):
        # Transition to Stage 2: Unfreeze layer4 + fc at epoch head_epochs + 1
        if epoch == config.head_epochs + 1:
            model.unfreeze_layer4()
            stage2_counts = count_parameters(model)
            print(
                f"\n[STAGE 2] Fine-tuning layer4 + fc (lr={config.finetune_lr}) | "
                f"Trainable params: {stage2_counts['trainable']:,} / {stage2_counts['total']:,}"
            )
            optimizer = Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=config.finetune_lr,
                weight_decay=config.weight_decay,
            )
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=config.lr_scheduler_factor,
                patience=config.lr_scheduler_patience,
                min_lr=config.min_lr,
            )
            # Reset early stopping patience counter when entering fine-tuning stage
            early_stopper.counter = 0
            early_stopper.should_stop = False
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        start_time = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)
        elapsed = time.perf_counter() - start_time

        scheduler.step(val_metrics["loss"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            best_val_acc = val_metrics["accuracy"]
            save_checkpoint(
                checkpoint_path=config.checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=best_val_loss,
                best_val_acc=best_val_acc,
                audio_config=audio_config,
                spec_config=spec_config,
            )

        record = {
            "epoch": epoch,
            "stage": model.strategy,
            "train_loss": round(train_metrics["loss"], 6),
            "train_acc": round(train_metrics["accuracy"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_acc": round(val_metrics["accuracy"], 6),
            "learning_rate": current_lr,
            "epoch_time_sec": round(elapsed, 2),
        }
        history.append(record)

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{config.total_epochs:02d} [{model.strategy}] | "
            f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']*100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']*100:.2f}% | "
            f"LR: {current_lr:.2e} | {elapsed:.1f}s{marker}"
        )

        # Apply EarlyStopping during Stage 2 fine-tuning
        if epoch > config.head_epochs:
            early_stopper.step(val_metrics["loss"])
            if early_stopper.should_stop:
                print(
                    f"[INFO] EarlyStopping triggered at epoch {epoch} "
                    f"(best val_loss={best_val_loss:.4f}, best val_acc={best_val_acc*100:.2f}%)."
                )
                break

    csv_path, json_path = save_training_history(history, config.results_dir)
    loss_plot, acc_plot = plot_training_curves(history, config.results_dir, config.head_epochs)

    print("\n=== Training Complete ===")
    print(f"Best Checkpoint:   {config.checkpoint_path} (val_loss={best_val_loss:.4f}, val_acc={best_val_acc*100:.2f}%)")
    print(f"History CSV/JSON:  {csv_path}, {json_path}")
    print(f"Loss/Acc Plots:    {loss_plot}, {acc_plot}")
    return history


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(
        description="Train Pretrained ResNet18 for Deepfake Audio Detection."
    )
    parser.add_argument("--metadata-csv", type=Path, default=Path("dataset/metadata.csv"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("models/best_resnet18.pth"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=20, help="Total epochs (15-25).")
    parser.add_argument("--head-epochs", type=int, default=5, help="Initial frozen-backbone epochs.")
    parser.add_argument("--batch-size", type=int, default=None, choices=[8, 16], help="Batch size (8 or 16).")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="Stage 1 head learning rate.")
    parser.add_argument("--finetune-lr", type=float, default=1e-4, help="Stage 2 layer4 fine-tuning LR.")
    parser.add_argument("--patience", type=int, default=5, help="EarlyStopping patience.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--no-weighted-sampler",
        action="store_true",
        help="Disable WeightedRandomSampler and use CrossEntropyLoss class weights instead.",
    )
    args = parser.parse_args()

    use_weighted_sampler = not args.no_weighted_sampler
    return TrainingConfig(
        metadata_csv=args.metadata_csv,
        checkpoint_path=args.checkpoint_path,
        results_dir=args.results_dir,
        total_epochs=args.epochs,
        head_epochs=args.head_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        head_lr=args.head_lr,
        finetune_lr=args.finetune_lr,
        early_stopping_patience=args.patience,
        use_weighted_sampler=use_weighted_sampler,
        use_class_weights=not use_weighted_sampler,
    )


if __name__ == "__main__":
    cfg = parse_args()
    run_training(cfg)
