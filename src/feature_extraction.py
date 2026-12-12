"""Feature extraction and visualization module for Deepfake Audio Detection.

Phase 3 (Audio Preprocessing and Feature Extraction):
Converts preprocessed 1D audio waveforms into 3-channel 224x224 ImageNet-normalized
log Mel-spectrogram tensors suitable for a pretrained ResNet18 CNN.

Uses the exact same pipeline for training and inference:
- Mel-spectrogram with n_fft=1024, hop_length=256, n_mels=128
- Power-to-dB log scaling via librosa.power_to_db
- Consistent min-max scaling to [0.0, 1.0]
- Conversion to 3 channels (3, H, W)
- Bilinear resize to (224, 224)
- ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from src.preprocessing import (
    DEFAULT_SAMPLE_RATE,
    AudioPreprocessConfig,
    load_audio,
    preprocess_audio,
)

DEFAULT_N_FFT: int = 1024
DEFAULT_HOP_LENGTH: int = 256
DEFAULT_N_MELS: int = 128
RESNET_INPUT_SIZE: Tuple[int, int] = (224, 224)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class SpectrogramConfig:
    """Immutable Mel-spectrogram and ResNet18 tensor configuration."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    n_fft: int = DEFAULT_N_FFT
    hop_length: int = DEFAULT_HOP_LENGTH
    n_mels: int = DEFAULT_N_MELS
    top_db: float = 80.0
    target_size: Tuple[int, int] = RESNET_INPUT_SIZE
    imagenet_mean: Tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: Tuple[float, float, float] = IMAGENET_STD


def extract_mel_spectrogram(
    waveform: np.ndarray,
    config: SpectrogramConfig = SpectrogramConfig(),
) -> np.ndarray:
    """Compute a log-scaled Mel-spectrogram (dB) from a preprocessed 1D waveform.

    Parameters match Phase 3 specification:
        - n_fft = 1024
        - hop_length = 256
        - n_mels = 128
        - Log scale via ``librosa.power_to_db``
    """
    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        power=2.0,
    )
    log_mel_db = librosa.power_to_db(mel_power, ref=np.max, top_db=config.top_db)
    return log_mel_db.astype(np.float32, copy=False)


def normalize_log_mel_spectrogram(
    log_mel_db: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Normalize a log Mel-spectrogram consistently into [0.0, 1.0]."""
    spec = np.asarray(log_mel_db, dtype=np.float32)
    min_val = float(np.min(spec))
    max_val = float(np.max(spec))
    value_range = max_val - min_val

    if value_range < epsilon:
        return np.zeros_like(spec, dtype=np.float32)

    normalized = (spec - min_val) / value_range
    return np.clip(normalized, 0.0, 1.0).astype(np.float32, copy=False)


def spectrogram_to_resnet_tensor(
    log_mel_db: np.ndarray,
    config: SpectrogramConfig = SpectrogramConfig(),
) -> torch.Tensor:
    """Convert a 2D log Mel-spectrogram into a (3, 224, 224) ImageNet-normalized tensor."""
    norm_spec = normalize_log_mel_spectrogram(log_mel_db)

    # Convert (H, W) -> (1, 1, H, W) for bilinear resize, then expand to 3 channels
    tensor_2d = torch.from_numpy(norm_spec).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    resized = F.interpolate(
        tensor_2d,
        size=config.target_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)  # (1, 224, 224)

    three_channel = resized.repeat(3, 1, 1)  # (3, 224, 224)
    normalized_tensor = TF.normalize(
        three_channel,
        mean=list(config.imagenet_mean),
        std=list(config.imagenet_std),
    )
    return normalized_tensor.to(dtype=torch.float32)


def waveform_to_resnet_tensor(
    waveform: np.ndarray,
    spec_config: SpectrogramConfig = SpectrogramConfig(),
) -> torch.Tensor:
    """Convert a preprocessed fixed-duration waveform into a (3, 224, 224) tensor."""
    log_mel_db = extract_mel_spectrogram(waveform, config=spec_config)
    return spectrogram_to_resnet_tensor(log_mel_db, config=spec_config)


def audio_file_to_resnet_tensor(
    file_path: Union[str, Path],
    audio_config: AudioPreprocessConfig = AudioPreprocessConfig(),
    spec_config: SpectrogramConfig = SpectrogramConfig(),
) -> torch.Tensor:
    """End-to-end deterministic transformation from an audio file to a (3, 224, 224) tensor.

    This single entry point is used identically across training, validation,
    testing, and inference.
    """
    waveform = preprocess_audio(file_path, config=audio_config)
    return waveform_to_resnet_tensor(waveform, spec_config=spec_config)


def visualize_real_vs_fake(
    real_audio_path: Union[str, Path],
    fake_audio_path: Union[str, Path],
    output_path: Optional[Path] = Path("results/real_vs_fake_spectrograms.png"),
    show_plot: bool = False,
    audio_config: AudioPreprocessConfig = AudioPreprocessConfig(),
    spec_config: SpectrogramConfig = SpectrogramConfig(),
) -> Path:
    """Display original waveforms and log Mel-spectrograms for REAL and FAKE audio."""
    real_raw, real_sr = load_audio(
        real_audio_path, target_sr=audio_config.sample_rate, mono=audio_config.mono
    )
    fake_raw, fake_sr = load_audio(
        fake_audio_path, target_sr=audio_config.sample_rate, mono=audio_config.mono
    )

    real_proc = preprocess_audio(real_audio_path, config=audio_config)
    fake_proc = preprocess_audio(fake_audio_path, config=audio_config)

    real_mel = extract_mel_spectrogram(real_proc, config=spec_config)
    fake_mel = extract_mel_spectrogram(fake_proc, config=spec_config)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Row 1: Original waveforms
    librosa.display.waveshow(real_raw, sr=real_sr, ax=axes[0, 0], color="#1f77b4")
    axes[0, 0].set_title(f"Original Waveform — REAL\n({Path(real_audio_path).name})")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")

    librosa.display.waveshow(fake_raw, sr=fake_sr, ax=axes[0, 1], color="#d62728")
    axes[0, 1].set_title(f"Original Waveform — FAKE\n({Path(fake_audio_path).name})")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")

    # Row 2: Log Mel-spectrograms
    img_real = librosa.display.specshow(
        real_mel,
        sr=spec_config.sample_rate,
        hop_length=spec_config.hop_length,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 0],
        cmap="magma",
    )
    axes[1, 0].set_title("Log Mel-Spectrogram (128 mels) — REAL")
    fig.colorbar(img_real, ax=axes[1, 0], format="%+2.0f dB")

    img_fake = librosa.display.specshow(
        fake_mel,
        sr=spec_config.sample_rate,
        hop_length=spec_config.hop_length,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 1],
        cmap="magma",
    )
    axes[1, 1].set_title("Log Mel-Spectrogram (128 mels) — FAKE")
    fig.colorbar(img_fake, ax=axes[1, 1], format="%+2.0f dB")

    plt.tight_layout()

    saved_path = output_path if output_path is not None else Path("results/real_vs_fake_spectrograms.png")
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saved_path, dpi=200)
    print(f"[INFO] Saved waveform & Mel-spectrogram comparison to: {saved_path}")

    if show_plot:
        plt.show()
    plt.close(fig)
    return saved_path


def _resolve_example_paths(
    metadata_csv: Optional[Path],
    real_path: Optional[Path],
    fake_path: Optional[Path],
) -> Tuple[Path, Path]:
    """Select one REAL and one FAKE example from explicit paths or metadata CSV."""
    if real_path is not None and fake_path is not None:
        return real_path, fake_path

    if metadata_csv is None or not metadata_csv.is_file():
        raise FileNotFoundError(
            "Provide either --real and --fake audio paths, or a valid --metadata CSV."
        )

    df = pd.read_csv(metadata_csv)
    real_rows = df[df["label"] == "REAL"]
    fake_rows = df[df["label"] == "FAKE"]
    if real_rows.empty or fake_rows.empty:
        raise ValueError("Metadata CSV must contain at least one REAL and one FAKE sample.")

    chosen_real = Path(real_rows.iloc[0]["audio_file"])
    chosen_fake = Path(fake_rows.iloc[0]["audio_file"])
    return chosen_real, chosen_fake


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract Mel-spectrogram features and visualize REAL vs FAKE examples."
    )
    parser.add_argument("--metadata", type=Path, default=Path("dataset/metadata.csv"))
    parser.add_argument("--real", type=Path, default=None, help="Path to a REAL audio sample.")
    parser.add_argument("--fake", type=Path, default=None, help="Path to a FAKE audio sample.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/real_vs_fake_spectrograms.png"),
        help="Output figure path.",
    )
    parser.add_argument("--show", action="store_true", help="Display Matplotlib window.")
    args = parser.parse_args()

    selected_real, selected_fake = _resolve_example_paths(args.metadata, args.real, args.fake)
    real_tensor = audio_file_to_resnet_tensor(selected_real)
    fake_tensor = audio_file_to_resnet_tensor(selected_fake)
    print(f"[INFO] REAL ResNet18 input tensor shape: {tuple(real_tensor.shape)}, dtype={real_tensor.dtype}")
    print(f"[INFO] FAKE ResNet18 input tensor shape: {tuple(fake_tensor.shape)}, dtype={fake_tensor.dtype}")

    visualize_real_vs_fake(
        real_audio_path=selected_real,
        fake_audio_path=selected_fake,
        output_path=args.output,
        show_plot=args.show,
    )
