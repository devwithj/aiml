"""Evaluation pipeline for the trained Pretrained ResNet18 Deepfake Classifier.

Phase 6 (ResNet18 Model Evaluation):
Evaluates ``models/best_resnet18.pth`` exclusively on the official ASVspoof 2019
LA evaluation split (``split == "test"`` in ``dataset/metadata.csv``):
- Computes Accuracy, Precision, Recall, F1-score (overall + class-wise REAL/FAKE).
- Computes Confusion Matrix (TP, TN, FP, FN, FAR, FRR) and Classification Report.
- Computes ROC curve, ROC-AUC score, and Equal Error Rate (EER).
- Visualizes Confusion Matrix using Seaborn and ROC Curve using Matplotlib.
- Saves all evaluation metrics, reports, plots, and per-sample predictions to ``results/``.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_loader import DeepfakeAudioDataset, load_metadata_csv, safe_collate_fn
from src.feature_extraction import SpectrogramConfig
from src.model import CLASS_NAMES, DeepfakeResNet18, get_device
from src.preprocessing import AudioPreprocessConfig


def load_checkpoint_for_evaluation(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[DeepfakeResNet18, AudioPreprocessConfig, SpectrogramConfig, Dict[str, Any]]:
    """Load trained ResNet18 checkpoint safely on CPU or CUDA GPU."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found at '{checkpoint_path}'. "
            "Run Phase 5 training ('python -m src.train') first."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = checkpoint.get("model_config", {})

    num_classes = int(model_cfg.get("num_classes", 2))
    model = DeepfakeResNet18(
        num_classes=num_classes,
        pretrained=False,  # Weights will be loaded directly from trained checkpoint
        strategy="frozen_backbone",
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    audio_cfg_dict = model_cfg.get("audio_config", {})
    spec_cfg_dict = model_cfg.get("spec_config", {})

    audio_config = AudioPreprocessConfig(
        sample_rate=int(audio_cfg_dict.get("sample_rate", 16000)),
        duration_sec=float(audio_cfg_dict.get("duration_sec", 4.0)),
        mono=bool(audio_cfg_dict.get("mono", True)),
        epsilon=float(audio_cfg_dict.get("epsilon", 1e-8)),
    )
    target_size = tuple(spec_cfg_dict.get("target_size", (224, 224)))
    spec_config = SpectrogramConfig(
        sample_rate=int(spec_cfg_dict.get("sample_rate", 16000)),
        n_fft=int(spec_cfg_dict.get("n_fft", 1024)),
        hop_length=int(spec_cfg_dict.get("hop_length", 256)),
        n_mels=int(spec_cfg_dict.get("n_mels", 128)),
        top_db=float(spec_cfg_dict.get("top_db", 80.0)),
        target_size=(int(target_size[0]), int(target_size[1])),
    )

    return model, audio_config, spec_config, checkpoint


def compute_equal_error_rate(
    y_true: np.ndarray,
    y_score_fake: np.ndarray,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute Equal Error Rate (EER) and its operating threshold from ROC points.

    In our binary label convention (0 = REAL/bonafide, 1 = FAKE/spoof):
    - FPR = False Acceptance Rate (REAL falsely flagged or accepted depending on convention)
    - FNR = 1 - TPR = miss rate on positive class
    At EER, FPR == FNR.
    """
    if len(np.unique(y_true)) < 2:
        return None, None

    fpr, tpr, thresholds = roc_curve(y_true, y_score_fake, pos_label=1)
    fnr = 1.0 - tpr

    try:
        eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
        eer_threshold = float(interp1d(fpr, thresholds)(eer))
    except Exception:
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        eer_threshold = float(thresholds[idx])

    return eer, eer_threshold


@torch.no_grad()
def generate_test_predictions(
    model: DeepfakeResNet18,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched ResNet18 inference on the evaluation split."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, labels in tqdm(test_loader, desc="Evaluating", unit="batch"):
        if images.numel() == 0:
            continue

        images = images.to(device, non_blocking=(device.type == "cuda"))
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

        del images, logits, probs, preds

    if not all_targets:
        raise RuntimeError("No valid evaluation samples were processed.")

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)  # Shape (N, 2): [P(REAL), P(FAKE)]
    return y_true, y_pred, y_probs


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
) -> Dict[str, Any]:
    """Compute comprehensive Scikit-learn classification metrics and EER."""
    acc = float(accuracy_score(y_true, y_pred))

    # Macro & weighted summaries
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    precision_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Binary metrics treating FAKE (1) as positive class
    precision_fake = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall_fake = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_fake = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    precision_real = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    recall_real = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_real = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # With labels=[0 (REAL), 1 (FAKE)]:
    # cm[0, 0] = True REAL (TN if FAKE=positive)
    # cm[0, 1] = REAL predicted as FAKE (FP if FAKE=positive / False Rejection of bonafide)
    # cm[1, 0] = FAKE predicted as REAL (FN if FAKE=positive / False Acceptance of spoof)
    # cm[1, 1] = True FAKE (TP if FAKE=positive)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    far_spoof = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0  # FAKE accepted as REAL
    frr_bonafide = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0  # REAL rejected as FAKE

    fake_scores = y_probs[:, 1]
    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, fake_scores)) if has_both_classes else None
    eer, eer_threshold = compute_equal_error_rate(y_true, fake_scores)

    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )

    return {
        "total_samples": int(len(y_true)),
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "class_wise": {
            "REAL": {
                "precision": precision_real,
                "recall": recall_real,
                "f1_score": f1_real,
                "support": int((y_true == 0).sum()),
            },
            "FAKE": {
                "precision": precision_fake,
                "recall": recall_fake,
                "f1_score": f1_fake,
                "support": int((y_true == 1).sum()),
            },
        },
        "confusion_matrix": cm.tolist(),
        "confusion_breakdown_fake_positive": {
            "TP_fake_detected": tp,
            "TN_real_verified": tn,
            "FP_real_flagged_as_fake_false_rejection": fp,
            "FN_fake_accepted_as_real_false_acceptance": fn,
            "false_acceptance_rate_FAR": far_spoof,
            "false_rejection_rate_FRR": frr_bonafide,
        },
        "roc_auc": roc_auc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot and save a Seaborn confusion matrix heatmap with counts and row percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=list(CLASS_NAMES),
        yticklabels=list(CLASS_NAMES),
        cbar=True,
        linewidths=0.8,
        ax=ax,
    )
    ax.set_title("ResNet18 Confusion Matrix — ASVspoof 2019 LA Evaluation Split")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def save_roc_curve_plot(
    y_true: np.ndarray,
    y_score_fake: np.ndarray,
    roc_auc: Optional[float],
    eer: Optional[float],
    output_path: Path,
) -> Optional[Path]:
    """Plot and save the ROC curve with AUC and Equal Error Rate (EER) point."""
    if len(np.unique(y_true)) < 2:
        return None

    fpr, tpr, _ = roc_curve(y_true, y_score_fake, pos_label=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    auc_label = f"ResNet18 ROC (AUC = {roc_auc:.4f})" if roc_auc is not None else "ResNet18 ROC"
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.2, label=auc_label)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Baseline")

    if eer is not None:
        ax.scatter(
            [eer],
            [1.0 - eer],
            color="#d62728",
            zorder=5,
            label=f"EER = {eer * 100:.2f}%",
        )

    ax.set_title("ROC Curve — Deepfake Audio Detection (ResNet18)")
    ax.set_xlabel("False Positive Rate (Bonafide Rejected / False Alarm)")
    ax.set_ylabel("True Positive Rate (Spoof Recall)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def assess_generalization_fit(
    test_accuracy: float,
    history_csv: Path,
) -> Optional[Dict[str, Any]]:
    """Compare train, validation, and evaluation performance if training history exists."""
    if not history_csv.is_file():
        return None

    hist_df = pd.read_csv(history_csv)
    if hist_df.empty:
        return None

    best_row = hist_df.loc[hist_df["val_loss"].idxmin()]
    train_acc = float(best_row["train_acc"])
    val_acc = float(best_row["val_acc"])
    train_val_gap = train_acc - val_acc
    val_test_gap = val_acc - test_accuracy

    if train_acc < 0.70 and val_acc < 0.70:
        diagnosis = "Underfitting: low accuracy on both training and validation splits."
    elif train_val_gap > 0.08 or val_test_gap > 0.10:
        diagnosis = (
            "Overfitting / Domain Generalization Gap: training/validation accuracy "
            "noticeably exceeds unseen evaluation performance."
        )
    else:
        diagnosis = "Well-fitted: training, validation, and evaluation performance are closely aligned."

    return {
        "best_epoch": int(best_row["epoch"]),
        "train_acc_at_best_epoch": train_acc,
        "val_acc_at_best_epoch": val_acc,
        "eval_test_acc": float(test_accuracy),
        "train_minus_val_gap": round(train_val_gap, 6),
        "val_minus_test_gap": round(val_test_gap, 6),
        "diagnosis": diagnosis,
    }


def run_evaluation(
    checkpoint_path: Path = Path("models/best_resnet18.pth"),
    metadata_csv: Path = Path("dataset/metadata.csv"),
    results_dir: Path = Path("results"),
    batch_size: int = 16,
    num_workers: int = 0,
) -> Dict[str, Any]:
    """Evaluate models/best_resnet18.pth strictly on the official ASVspoof test split."""
    device = get_device()
    print(f"[INFO] Active compute device: {device}")

    model, audio_config, spec_config, checkpoint = load_checkpoint_for_evaluation(
        checkpoint_path=checkpoint_path,
        device=device,
    )
    print(
        f"[INFO] Loaded checkpoint '{checkpoint_path}' "
        f"(epoch={checkpoint.get('epoch')}, best_val_loss={checkpoint.get('best_val_loss')})"
    )

    test_df = load_metadata_csv(metadata_csv, split="test")
    if test_df.empty:
        raise RuntimeError("Official evaluation split ('test') is empty in metadata CSV.")

    test_dataset = DeepfakeAudioDataset(
        metadata_df=test_df,
        audio_config=audio_config,
        spec_config=spec_config,
        skip_corrupted=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=safe_collate_fn,
    )

    y_true, y_pred, y_probs = generate_test_predictions(model, test_loader, device)
    metrics = evaluate_predictions(y_true, y_pred, y_probs)

    results_dir.mkdir(parents=True, exist_ok=True)
    cm_path = save_confusion_matrix_plot(
        y_true=y_true,
        y_pred=y_pred,
        output_path=results_dir / "confusion_matrix.png",
    )
    roc_path = save_roc_curve_plot(
        y_true=y_true,
        y_score_fake=y_probs[:, 1],
        roc_auc=metrics["roc_auc"],
        eer=metrics["eer"],
        output_path=results_dir / "roc_curve.png",
    )

    fit_assessment = assess_generalization_fit(
        test_accuracy=metrics["accuracy"],
        history_csv=results_dir / "training_history.csv",
    )
    if fit_assessment is not None:
        metrics["fit_assessment"] = fit_assessment

    # Save classification report text
    report_txt_path = results_dir / "classification_report.txt"
    report_txt_path.write_text(metrics["classification_report_text"], encoding="utf-8")

    # Save per-sample predictions
    pred_df = test_df.copy()
    pred_df["true_label"] = [CLASS_NAMES[i] for i in y_true]
    pred_df["pred_label"] = [CLASS_NAMES[i] for i in y_pred]
    pred_df["prob_real"] = y_probs[:, 0]
    pred_df["prob_fake"] = y_probs[:, 1]
    pred_csv_path = results_dir / "test_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)

    # Save JSON summary (exclude multiline text duplicate from JSON if desired, or keep all)
    metrics_json_path = results_dir / "evaluation_metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print("\n=== ASVspoof 2019 LA Evaluation Results ===")
    print(f"Total Evaluated:    {metrics['total_samples']:,}")
    print(f"Accuracy:           {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (Macro):  {metrics['precision_macro'] * 100:.2f}%")
    print(f"Recall (Macro):     {metrics['recall_macro'] * 100:.2f}%")
    print(f"F1-Score (Macro):   {metrics['f1_macro'] * 100:.2f}%")
    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC Score:      {metrics['roc_auc']:.4f}")
    if metrics["eer"] is not None:
        print(f"Equal Error Rate:   {metrics['eer'] * 100:.2f}% (threshold={metrics['eer_threshold']:.4f})")

    print("\n=== Classification Report ===")
    print(metrics["classification_report_text"])

    if fit_assessment is not None:
        print(f"[INFO] Fit Assessment: {fit_assessment['diagnosis']}")

    print(f"[INFO] Saved metrics JSON:       {metrics_json_path}")
    print(f"[INFO] Saved confusion matrix:   {cm_path}")
    if roc_path is not None:
        print(f"[INFO] Saved ROC curve:          {roc_path}")
    print(f"[INFO] Saved predictions CSV:    {pred_csv_path}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained ResNet18 model on the ASVspoof 2019 LA evaluation split."
    )
    parser.add_argument("--checkpoint-path", type=Path, default=Path("models/best_resnet18.pth"))
    parser.add_argument("--metadata-csv", type=Path, default=Path("dataset/metadata.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        checkpoint_path=args.checkpoint_path,
        metadata_csv=args.metadata_csv,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
