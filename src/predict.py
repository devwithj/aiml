"""Single-audio inference module for Deepfake Audio Detection & Verification.

Phase 7 (Deepfake Audio Prediction):
- Accepts a user-provided audio file (primarily WAV; also supports FLAC/MP3/OGG).
- Validates file existence, format, non-emptiness, and audio readability.
- Loads ``models/best_resnet18.pth`` safely on CPU or CUDA GPU.
- Reconstructs ``DeepfakeResNet18`` (with ``nn.Linear(512, 2)``) in ``eval()`` mode.
- Applies the exact same Librosa preprocessing, log Mel-spectrogram extraction,
  3-channel 224x224 resizing, and ImageNet normalization used during training.
- Runs ResNet18 + Softmax to return ``REAL`` or ``FAKE`` and both probabilities.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from src.feature_extraction import (
    SpectrogramConfig,
    extract_mel_spectrogram,
    spectrogram_to_resnet_tensor,
)
from src.model import CLASS_NAMES, DeepfakeResNet18, get_device
from src.preprocessing import (
    AudioPreprocessConfig,
    AudioProcessingError,
    fix_audio_duration,
    load_audio,
    normalize_waveform,
)

SUPPORTED_AUDIO_EXTENSIONS: Tuple[str, ...] = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


class InferenceError(RuntimeError):
    """Base error for deepfake audio prediction failures."""


class CheckpointNotFoundError(InferenceError):
    """Raised when the trained ResNet18 checkpoint file is missing or invalid."""


class UnsupportedAudioFormatError(InferenceError):
    """Raised when the input file extension is not a supported audio format."""


class InvalidAudioError(InferenceError):
    """Raised when an audio file is missing, empty, silent, or corrupted."""


def validate_audio_file(
    audio_path: Union[str, Path],
    supported_extensions: Tuple[str, ...] = SUPPORTED_AUDIO_EXTENSIONS,
) -> Path:
    """Validate that the input audio file exists, has a supported format, and is non-empty."""
    path = Path(audio_path)

    if not path.exists():
        raise InvalidAudioError(f"Audio file not found: '{path}'")
    if not path.is_file():
        raise InvalidAudioError(f"Provided path is not a file: '{path}'")

    ext = path.suffix.lower()
    if ext not in supported_extensions:
        raise UnsupportedAudioFormatError(
            f"Unsupported audio format '{ext or '<none>'}' for '{path.name}'. "
            f"Supported formats: {', '.join(supported_extensions)}"
        )

    if path.stat().st_size == 0:
        raise InvalidAudioError(f"Audio recording is empty (0 bytes): '{path}'")

    return path


def load_checkpoint_bundle(
    checkpoint_path: Path = Path("models/best_resnet18.pth"),
    device: Optional[torch.device] = None,
) -> Tuple[
    DeepfakeResNet18,
    AudioPreprocessConfig,
    SpectrogramConfig,
    List[str],
    torch.device,
]:
    """Load models/best_resnet18.pth and reconstruct the exact trained ResNet18 model."""
    selected_device = device if device is not None else get_device()
    ckpt_path = Path(checkpoint_path)

    if not ckpt_path.is_file():
        raise CheckpointNotFoundError(
            f"Model checkpoint not found at '{ckpt_path}'. "
            "Train the ResNet18 model first ('python -m src.train')."
        )

    try:
        checkpoint: Dict[str, Any] = torch.load(
            ckpt_path,
            map_location=selected_device,
            weights_only=False,
        )
    except Exception as exc:
        raise CheckpointNotFoundError(
            f"Failed to load model checkpoint '{ckpt_path}': {exc}"
        ) from exc

    if "model_state_dict" not in checkpoint:
        raise CheckpointNotFoundError(
            f"Invalid checkpoint '{ckpt_path}': missing 'model_state_dict'."
        )

    model_cfg = checkpoint.get("model_config", {})
    num_classes = int(model_cfg.get("num_classes", 2))
    class_names = list(checkpoint.get("class_names", list(CLASS_NAMES)))
    if len(class_names) != 2:
        raise CheckpointNotFoundError(
            f"Expected 2 class names in checkpoint, got {class_names}."
        )

    model = DeepfakeResNet18(
        num_classes=num_classes,
        pretrained=False,  # Checkpoint supplies trained weights directly
        strategy="frozen_backbone",
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise CheckpointNotFoundError(
            f"Checkpoint weights do not match DeepfakeResNet18 architecture: {exc}"
        ) from exc

    model.to(selected_device)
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

    return model, audio_config, spec_config, class_names, selected_device


def load_trained_model(
    checkpoint_path: Path = Path("models/best_resnet18.pth"),
    device: Optional[torch.device] = None,
) -> DeepfakeResNet18:
    """Load trained ResNet18 weights safely on CPU or CUDA GPU in eval mode."""
    model, _, _, _, _ = load_checkpoint_bundle(
        checkpoint_path=checkpoint_path,
        device=device,
    )
    return model


def preprocess_for_inference(
    audio_path: Path,
    audio_config: AudioPreprocessConfig,
    spec_config: SpectrogramConfig,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, int]:
    """Run the exact training preprocessing pipeline and return tensor + intermediates."""
    try:
        raw_waveform, sr = load_audio(
            file_path=audio_path,
            target_sr=audio_config.sample_rate,
            mono=audio_config.mono,
        )
    except AudioProcessingError as exc:
        raise InvalidAudioError(str(exc)) from exc

    if float(np.max(np.abs(raw_waveform))) < audio_config.epsilon:
        raise InvalidAudioError(
            f"Audio recording is empty/silent (zero signal energy): '{audio_path.name}'"
        )

    try:
        norm_waveform = normalize_waveform(raw_waveform, epsilon=audio_config.epsilon)
        fixed_waveform = fix_audio_duration(
            norm_waveform,
            sample_rate=sr,
            duration_sec=audio_config.duration_sec,
        )
        log_mel_db = extract_mel_spectrogram(fixed_waveform, config=spec_config)
        resnet_tensor = spectrogram_to_resnet_tensor(log_mel_db, config=spec_config)
    except Exception as exc:
        raise InvalidAudioError(
            f"Audio preprocessing failed for '{audio_path.name}': {exc}"
        ) from exc

    return resnet_tensor, raw_waveform, log_mel_db, sr


@torch.no_grad()
def predict_from_loaded_model(
    audio_path: Union[str, Path],
    model: DeepfakeResNet18,
    audio_config: AudioPreprocessConfig,
    spec_config: SpectrogramConfig,
    class_names: List[str],
    device: torch.device,
    wav_only: bool = False,
    return_intermediates: bool = False,
) -> Dict[str, Any]:
    """Predict REAL vs. FAKE on a single audio file using a preloaded ResNet18 model."""
    allowed = (".wav",) if wav_only else SUPPORTED_AUDIO_EXTENSIONS
    validated_path = validate_audio_file(audio_path, supported_extensions=allowed)

    tensor, raw_waveform, log_mel_db, sr = preprocess_for_inference(
        audio_path=validated_path,
        audio_config=audio_config,
        spec_config=spec_config,
    )

    model.eval()
    batch_tensor = tensor.unsqueeze(0).to(device)  # (1, 3, 224, 224)
    logits = model(batch_tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

    real_prob = float(probs[0].item())
    fake_prob = float(probs[1].item())
    pred_idx = int(torch.argmax(probs).item())
    predicted_label = str(class_names[pred_idx])

    result: Dict[str, Any] = {
        "audio_file": str(validated_path),
        "predicted_label": predicted_label,
        "predicted_index": pred_idx,
        "real_probability": real_prob,
        "fake_probability": fake_prob,
        "confidence": max(real_prob, fake_prob),
        "device": str(device),
    }

    if return_intermediates:
        result["raw_waveform"] = raw_waveform
        result["log_mel_db"] = log_mel_db
        result["sample_rate"] = sr

    return result


def predict_audio(
    audio_path: Union[str, Path],
    checkpoint_path: Path = Path("models/best_resnet18.pth"),
    device: Optional[torch.device] = None,
    wav_only: bool = False,
) -> Dict[str, Any]:
    """Load models/best_resnet18.pth and classify a single audio file as REAL or FAKE."""
    model, audio_config, spec_config, class_names, selected_device = load_checkpoint_bundle(
        checkpoint_path=checkpoint_path,
        device=device,
    )
    return predict_from_loaded_model(
        audio_path=audio_path,
        model=model,
        audio_config=audio_config,
        spec_config=spec_config,
        class_names=class_names,
        device=selected_device,
        wav_only=wav_only,
        return_intermediates=False,
    )


def format_prediction_result(result: Dict[str, Any]) -> str:
    """Format prediction output cleanly for terminal display."""
    real_pct = float(result["real_probability"]) * 100.0
    fake_pct = float(result["fake_probability"]) * 100.0
    return (
        f"Audio Classification: {result['predicted_label']}\n\n"
        f"REAL Probability: {real_pct:.2f}%\n"
        f"FAKE Probability: {fake_pct:.2f}%"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify a single WAV audio file as REAL or FAKE using trained ResNet18."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to the input audio file (e.g., sample.wav).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("models/best_resnet18.pth"),
        help="Path to trained ResNet18 checkpoint.",
    )
    parser.add_argument(
        "--wav-only",
        action="store_true",
        help="Strictly enforce .wav extension only.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    try:
        prediction = predict_audio(
            audio_path=cli_args.audio,
            checkpoint_path=cli_args.checkpoint_path,
            wav_only=cli_args.wav_only,
        )
        print(format_prediction_result(prediction))
    except InferenceError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
