"""Audio preprocessing module for the Deepfake Audio Detection system.

Phase 3 (Audio Preprocessing and Feature Extraction):
Implements a deterministic, CPU-compatible Librosa/NumPy audio preprocessing
pipeline shared identically across training, validation, testing, and inference:
1. Load audio using Librosa (supports WAV, FLAC, MP3, OGG, etc.).
2. Convert to mono.
3. Resample to 16,000 Hz.
4. Apply consistent fixed-duration padding/truncation.
5. Apply peak amplitude normalization.
6. Validate and reject missing, empty, or corrupted audio files.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np

DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_DURATION_SEC: float = 4.0
DEFAULT_NUM_SAMPLES: int = int(DEFAULT_SAMPLE_RATE * DEFAULT_DURATION_SEC)


class AudioProcessingError(RuntimeError):
    """Raised when an audio file is missing, empty, or corrupted."""


@dataclass(frozen=True)
class AudioPreprocessConfig:
    """Immutable configuration guaranteeing identical train and inference preprocessing."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    duration_sec: float = DEFAULT_DURATION_SEC
    mono: bool = True
    epsilon: float = 1e-8

    @property
    def target_num_samples(self) -> int:
        return int(self.sample_rate * self.duration_sec)


def load_audio(
    file_path: Union[str, Path],
    target_sr: int = DEFAULT_SAMPLE_RATE,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load an audio file using Librosa, converting to mono and resampling to target_sr.

    Args:
        file_path: Path to the input audio file (WAV, FLAC, etc.).
        target_sr: Target sample rate in Hz (default: 16,000 Hz).
        mono: Convert multi-channel audio to single-channel mono if True.

    Returns:
        Tuple of ``(waveform, sample_rate)`` where ``waveform`` is a 1D float32 array.

    Raises:
        AudioProcessingError: If the file does not exist, is empty, fails to decode,
            or contains non-finite values.
    """
    path = Path(file_path)
    if not path.is_file():
        raise AudioProcessingError(f"Audio file not found: {path}")

    if path.stat().st_size == 0:
        raise AudioProcessingError(f"Audio file is empty (0 bytes): {path}")

    try:
        waveform, sr = librosa.load(str(path), sr=target_sr, mono=mono)
    except Exception as exc:
        raise AudioProcessingError(f"Failed to load audio file '{path}': {exc}") from exc

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = librosa.to_mono(waveform)

    if waveform.size == 0:
        raise AudioProcessingError(f"Decoded waveform is empty: {path}")

    if not np.isfinite(waveform).all():
        raise AudioProcessingError(f"Waveform contains NaN or Inf values: {path}")

    return waveform, int(sr)


def fix_audio_duration(
    waveform: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    duration_sec: float = DEFAULT_DURATION_SEC,
) -> np.ndarray:
    """Enforce a fixed waveform length via deterministic truncation or zero-padding.

    - Clips longer than ``duration_sec`` are deterministically truncated to the
      first ``target_len`` samples.
    - Clips shorter than ``duration_sec`` are right-padded with zeros.
    """
    target_len = int(sample_rate * duration_sec)
    if target_len <= 0:
        raise ValueError(f"Target sample length must be positive; got {target_len}.")

    current_len = waveform.shape[0]
    if current_len == target_len:
        return waveform.astype(np.float32, copy=False)

    if current_len > target_len:
        return waveform[:target_len].astype(np.float32, copy=False)

    pad_width = target_len - current_len
    return np.pad(waveform, (0, pad_width), mode="constant", constant_values=0.0).astype(
        np.float32, copy=False
    )


def normalize_waveform(waveform: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Apply peak amplitude normalization to scale the waveform into [-1.0, 1.0]."""
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise AudioProcessingError("Cannot normalize an empty waveform.")
    if not np.isfinite(waveform).all():
        raise AudioProcessingError("Cannot normalize waveform with non-finite values.")

    peak = float(np.max(np.abs(waveform)))
    if peak < epsilon:
        return np.zeros_like(waveform, dtype=np.float32)

    return (waveform / peak).astype(np.float32, copy=False)


def preprocess_audio(
    file_path: Union[str, Path],
    config: AudioPreprocessConfig = AudioPreprocessConfig(),
) -> np.ndarray:
    """Run the full preprocessing pipeline on a single audio file.

    Steps:
        1. Load audio and convert to mono.
        2. Resample to 16,000 Hz.
        3. Normalize waveform amplitude.
        4. Pad or truncate to fixed duration (default 4.0s -> 64,000 samples).
    """
    waveform, sr = load_audio(
        file_path=file_path,
        target_sr=config.sample_rate,
        mono=config.mono,
    )
    normalized = normalize_waveform(waveform, epsilon=config.epsilon)
    fixed_waveform = fix_audio_duration(
        normalized,
        sample_rate=sr,
        duration_sec=config.duration_sec,
    )
    return fixed_waveform
