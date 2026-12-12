"""PyTorch Dataset and DataLoader pipeline for Deepfake Audio Detection.

Phase 3 (Audio Preprocessing and Feature Extraction):
- Integrates the shared Librosa/PyTorch Mel-spectrogram pipeline
  (``audio_file_to_resnet_tensor``) so training, validation, testing, and
  inference produce identical ``(3, 224, 224)`` ImageNet-normalized tensors.
- Supports batch processing via PyTorch ``DataLoader`` on CPU and CUDA GPU.
- Handles invalid or corrupted audio files gracefully via ``safe_collate_fn``.
- Preserves Phase 2 split isolation and training-only class imbalance handling.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.feature_extraction import SpectrogramConfig, audio_file_to_resnet_tensor
from src.preprocessing import AudioPreprocessConfig, AudioProcessingError

logger = logging.getLogger(__name__)

# Canonical label mapping: REAL -> 0, FAKE -> 1
CLASS_LABELS: Dict[str, int] = {
    "REAL": 0,
    "FAKE": 1,
}

VALID_SPLITS: Tuple[str, ...] = ("train", "validation", "test")


def load_metadata_csv(
    metadata_csv: Path,
    split: Optional[str] = None,
) -> pd.DataFrame:
    """Load the verified dataset metadata CSV and optionally filter by split."""
    if not metadata_csv.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found at {metadata_csv}. "
            "Run 'python -m src.prepare_dataset --asvspoof-root <path>' first."
        )

    df = pd.read_csv(metadata_csv)
    required_cols = {"audio_file", "label", "split"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing_cols)}")

    if "label_id" not in df.columns:
        df["label_id"] = df["label"].map(CLASS_LABELS)

    if df["label_id"].isna().any():
        raise ValueError("Metadata CSV contains unmapped labels; expected 'REAL' or 'FAKE'.")

    if split is not None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r}. Must be one of {VALID_SPLITS}.")
        df = df[df["split"] == split].reset_index(drop=True)

    return df


def get_split_class_counts(metadata_df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Return REAL and FAKE sample counts for each dataset split."""
    summary: Dict[str, Dict[str, int]] = {}
    for split_name in VALID_SPLITS:
        subset = metadata_df[metadata_df["split"] == split_name]
        real_count = int((subset["label"] == "REAL").sum())
        fake_count = int((subset["label"] == "FAKE").sum())
        summary[split_name] = {
            "REAL": real_count,
            "FAKE": fake_count,
            "total": len(subset),
        }
    return summary


def compute_class_weights_tensor(
    train_df: pd.DataFrame,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute balanced PyTorch class weights from the training split only."""
    if train_df.empty:
        raise ValueError("Training metadata DataFrame is empty.")
    if set(train_df["split"].unique()) != {"train"}:
        raise ValueError("Class weights must be computed exclusively from the 'train' split.")

    y_train = train_df["label_id"].astype(int).to_numpy()
    classes = np.array([CLASS_LABELS["REAL"], CLASS_LABELS["FAKE"]], dtype=int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    return weight_tensor.to(device) if device is not None else weight_tensor


def create_weighted_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler strictly for the training split."""
    if train_df.empty:
        raise ValueError("Training metadata DataFrame is empty.")
    if set(train_df["split"].unique()) != {"train"}:
        raise ValueError("WeightedRandomSampler may only be used on the 'train' split.")

    y_train = train_df["label_id"].astype(int).to_numpy()
    class_counts = np.bincount(y_train, minlength=2)
    if np.any(class_counts == 0):
        raise ValueError(f"Both classes must be present in train split; got counts={class_counts}.")

    per_class_weight = 1.0 / class_counts
    sample_weights = per_class_weight[y_train]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


class DeepfakeAudioDataset(Dataset):
    """PyTorch Dataset yielding (3, 224, 224) log Mel-spectrogram tensors."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        audio_config: AudioPreprocessConfig = AudioPreprocessConfig(),
        spec_config: SpectrogramConfig = SpectrogramConfig(),
        skip_corrupted: bool = True,
    ) -> None:
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.audio_config = audio_config
        self.spec_config = spec_config
        self.skip_corrupted = skip_corrupted

    def __len__(self) -> int:
        return len(self.metadata_df)

    def __getitem__(self, index: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        row = self.metadata_df.iloc[index]
        audio_path = Path(str(row["audio_file"]))
        label_id = int(row["label_id"])

        try:
            tensor = audio_file_to_resnet_tensor(
                file_path=audio_path,
                audio_config=self.audio_config,
                spec_config=self.spec_config,
            )
            expected_shape = (3, *self.spec_config.target_size)
            if tuple(tensor.shape) != expected_shape:
                raise RuntimeError(
                    f"Unexpected tensor shape {tuple(tensor.shape)}; expected {expected_shape}"
                )
            return tensor, torch.tensor(label_id, dtype=torch.long)
        except (AudioProcessingError, Exception) as exc:
            if not self.skip_corrupted:
                raise
            logger.warning("Skipping invalid/corrupted audio '%s': %s", audio_path, exc)
            return None


def safe_collate_fn(
    batch: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate valid batch samples while filtering out corrupted/skipped entries."""
    valid_items = [item for item in batch if item is not None]
    if not valid_items:
        return (
            torch.empty((0, 3, 224, 224), dtype=torch.float32),
            torch.empty((0,), dtype=torch.long),
        )

    images, labels = zip(*valid_items)
    return torch.stack(list(images), dim=0), torch.stack(list(labels), dim=0)


def create_dataloaders(
    metadata_csv: Path,
    batch_size: int = 32,
    num_workers: int = 0,
    use_weighted_sampler: bool = True,
    device: Optional[torch.device] = None,
    audio_config: AudioPreprocessConfig = AudioPreprocessConfig(),
    spec_config: SpectrogramConfig = SpectrogramConfig(),
    skip_corrupted: bool = True,
) -> Dict[str, DataLoader]:
    """Create split-isolated PyTorch DataLoaders for train, validation, and test."""
    full_df = load_metadata_csv(metadata_csv)
    pin_memory = device is not None and device.type == "cuda"

    loaders: Dict[str, DataLoader] = {}
    for split_name in VALID_SPLITS:
        split_df = full_df[full_df["split"] == split_name].reset_index(drop=True)
        dataset = DeepfakeAudioDataset(
            metadata_df=split_df,
            audio_config=audio_config,
            spec_config=spec_config,
            skip_corrupted=skip_corrupted,
        )

        if split_name == "train" and use_weighted_sampler:
            sampler = create_weighted_sampler(split_df)
            loaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=safe_collate_fn,
            )
        else:
            loaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split_name == "train"),
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=safe_collate_fn,
            )

    return loaders
