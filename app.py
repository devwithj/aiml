"""Streamlit Web Application for Deepfake Audio Detection & Verification.

Phase 8 (Streamlit Web Application):
Provides a clean, responsive dashboard integrating the trained ResNet18 CNN
inference pipeline from ``src/predict.py``:
- Upload WAV recordings and preview them with the built-in audio player.
- Display filename and audio duration (with invalid/empty file protection).
- Trigger live ResNet18 analysis via the ANALYZE AUDIO button and spinner.
- Display REAL AUDIO / FAKE AUDIO verdict banner, probabilities, probability
  bar chart, and log Mel-spectrogram visualization.
- Handle missing checkpoints and invalid audio files gracefully.
"""

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from src.model import get_device
from src.predict import (
    CheckpointNotFoundError,
    InferenceError,
    InvalidAudioError,
    UnsupportedAudioFormatError,
    load_checkpoint_bundle,
    predict_from_loaded_model,
)

DEFAULT_CHECKPOINT_PATH = Path("models/best_resnet18.pth")


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(checkpoint_path_str: str, mtime: float) -> Tuple[Any, ...]:
    """Cache the loaded ResNet18 checkpoint bundle across Streamlit reruns."""
    _ = mtime  # Included in cache key so updated checkpoints reload automatically
    return load_checkpoint_bundle(checkpoint_path=Path(checkpoint_path_str))


def inspect_uploaded_audio(temp_path: Path) -> float:
    """Validate non-empty uploaded WAV audio and return its duration in seconds."""
    if not temp_path.is_file() or temp_path.stat().st_size == 0:
        raise InvalidAudioError("Uploaded file is empty (0 bytes).")

    try:
        info = sf.info(str(temp_path))
        if info.frames <= 0 or info.samplerate <= 0:
            raise InvalidAudioError("Audio file contains zero frames or invalid sample rate.")
        return float(info.frames / info.samplerate)
    except InvalidAudioError:
        raise
    except Exception:
        try:
            duration = float(librosa.get_duration(path=str(temp_path)))
            if duration <= 0.0:
                raise InvalidAudioError("Audio duration is zero.")
            return duration
        except Exception as exc:
            raise InvalidAudioError(
                f"Could not read uploaded audio file. Ensure it is a valid WAV recording ({exc})."
            ) from exc


def build_probability_chart(real_prob: float, fake_prob: float) -> plt.Figure:
    """Create a clean horizontal probability bar chart for REAL vs. FAKE."""
    labels = ["REAL AUDIO", "FAKE AUDIO"]
    values = [real_prob * 100.0, fake_prob * 100.0]
    colors = ["#2e7d32", "#c62828"]

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.barh(labels, values, color=colors, height=0.52, edgecolor="none")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Confidence (%)")
    ax.set_title("ResNet18 Softmax Class Probabilities")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.8, 101.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


def build_spectrogram_figure(
    log_mel_db: np.ndarray,
    sample_rate: int,
    hop_length: int,
) -> plt.Figure:
    """Render the log Mel-spectrogram of the analyzed audio recording."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    img = librosa.display.specshow(
        log_mel_db,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=ax,
        cmap="magma",
    )
    ax.set_title("Log Mel-Spectrogram (128 Mel Bands, 16 kHz Mono)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.tight_layout()
    return fig


def render_sidebar(checkpoint_path: Path) -> Path:
    """Render system configuration and checkpoint status in the sidebar."""
    with st.sidebar:
        st.header("System Status")
        active_device = get_device()
        st.markdown(f"**Compute Device:** `{str(active_device).upper()}`")
        st.markdown("**Architecture:** `Pretrained ResNet18 (PyTorch)`")
        st.markdown("**Input Features:** `Log Mel-Spectrogram (3 × 224 × 224)`")

        st.divider()
        st.subheader("Model Checkpoint")
        ckpt_input = st.text_input(
            "Checkpoint Path",
            value=str(checkpoint_path),
            help="Path to the trained PyTorch ResNet18 checkpoint (.pth).",
        )
        resolved_ckpt = Path(ckpt_input)
        if resolved_ckpt.is_file():
            st.success(f"Checkpoint ready: `{resolved_ckpt.name}`")
        else:
            st.error(f"Missing checkpoint: `{resolved_ckpt}`")

        st.divider()
        st.caption(
            "Pipeline: Mono 16 kHz → Peak Normalization → 4.0 s Fixed Duration → "
            "Log Mel-Spectrogram → ImageNet Normalization → ResNet18 + Softmax"
        )

    return resolved_ckpt


def render_prediction_results(
    result: Dict[str, Any],
    hop_length: int,
) -> None:
    """Render verdict indicator, metrics, probability chart, and Mel-spectrogram."""
    predicted_label = str(result["predicted_label"]).upper()
    real_prob = float(result["real_probability"])
    fake_prob = float(result["fake_probability"])

    st.subheader("Authenticity Verification Result")

    if predicted_label == "REAL":
        st.success(
            f"### Verdict: REAL AUDIO\n"
            f"The ResNet18 model classifies this recording as **authentic human speech** "
            f"with **{real_prob * 100:.2f}%** confidence."
        )
    else:
        st.error(
            f"### Verdict: FAKE AUDIO\n"
            f"The ResNet18 model classifies this recording as **AI-generated / spoofed speech** "
            f"with **{fake_prob * 100:.2f}%** confidence."
        )

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric("Classification", f"{predicted_label} AUDIO")
    with metric_col2:
        st.metric("REAL Probability", f"{real_prob * 100:.2f}%")
    with metric_col3:
        st.metric("FAKE Probability", f"{fake_prob * 100:.2f}%")

    chart_col, spec_col = st.columns(2)
    with chart_col:
        prob_fig = build_probability_chart(real_prob=real_prob, fake_prob=fake_prob)
        st.pyplot(prob_fig, use_container_width=True)
        plt.close(prob_fig)

    with spec_col:
        spec_fig = build_spectrogram_figure(
            log_mel_db=result["log_mel_db"],
            sample_rate=int(result["sample_rate"]),
            hop_length=hop_length,
        )
        st.pyplot(spec_fig, use_container_width=True)
        plt.close(spec_fig)

    with st.expander("How was this prediction generated?", expanded=True):
        st.markdown(
            "1. **Audio Standardization:** Your uploaded WAV recording is converted to mono, "
            "resampled to **16,000 Hz**, peak-normalized, and aligned to a fixed **4.0-second** window.\n"
            "2. **Mel-Spectrogram Extraction:** A **128-band** log Mel-spectrogram (`n_fft=1024`, "
            "`hop_length=256`) captures time–frequency and harmonic patterns.\n"
            "3. **ResNet18 CNN Classification:** The spectrogram is converted into a 3-channel "
            "**224 × 224** ImageNet-normalized tensor and evaluated by the fine-tuned **Pretrained ResNet18** "
            "model using **Softmax** to compute `REAL` and `FAKE` probabilities."
        )


def main() -> None:
    """Render the main Streamlit Deepfake Audio Detection dashboard."""
    st.set_page_config(
        page_title="AI Deepfake Audio Detection",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("AI-Powered Deepfake Audio Detection and Authenticity Verification System")
    st.markdown(
        "Upload a **WAV** voice recording to analyze its acoustic time–frequency signature "
        "using a **Pretrained ResNet18 Convolutional Neural Network** trained on the "
        "ASVspoof 2019 Logical Access dataset."
    )

    checkpoint_path = render_sidebar(DEFAULT_CHECKPOINT_PATH)
    st.divider()

    st.subheader("1. Upload Audio Recording")
    uploaded_file = st.file_uploader(
        "Select a WAV audio file for authenticity analysis",
        type=["wav"],
        accept_multiple_files=False,
        help="Supported format: .wav",
    )

    if uploaded_file is None:
        st.info("Upload a `.wav` recording above to preview its metadata and run ResNet18 analysis.")
    else:
        audio_bytes = uploaded_file.getvalue()
        temp_path: Optional[Path] = None

        try:
            suffix = Path(uploaded_file.name).suffix or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(audio_bytes)
                temp_path = Path(tmp_file.name)

            duration_sec = inspect_uploaded_audio(temp_path)

            info_col1, info_col2 = st.columns([2, 1])
            with info_col1:
                st.audio(audio_bytes, format="audio/wav")
            with info_col2:
                st.markdown(f"**Filename:** `{uploaded_file.name}`")
                st.markdown(f"**Duration:** `{duration_sec:.2f} seconds`")

            analyze_clicked = st.button(
                "ANALYZE AUDIO",
                type="primary",
                use_container_width=True,
            )

            if analyze_clicked:
                if not checkpoint_path.is_file():
                    raise CheckpointNotFoundError(
                        f"Trained ResNet18 checkpoint not found at '{checkpoint_path}'. "
                        "Please complete Phase 5 training ('python -m src.train') first."
                    )

                with st.spinner("Analyzing audio with trained ResNet18 CNN..."):
                    mtime = checkpoint_path.stat().st_mtime
                    model, audio_cfg, spec_cfg, class_names, device = get_cached_model_bundle(
                        str(checkpoint_path.resolve()),
                        mtime,
                    )
                    result = predict_from_loaded_model(
                        audio_path=temp_path,
                        model=model,
                        audio_config=audio_cfg,
                        spec_config=spec_cfg,
                        class_names=class_names,
                        device=device,
                        wav_only=True,
                        return_intermediates=True,
                    )

                st.divider()
                render_prediction_results(result=result, hop_length=spec_cfg.hop_length)

        except CheckpointNotFoundError as exc:
            st.error(f"Missing Model Checkpoint: {exc}")
        except (UnsupportedAudioFormatError, InvalidAudioError, InferenceError) as exc:
            st.error(f"Audio Verification Error: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error while processing audio: {exc}")
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    st.divider()
    st.warning(
        "**Disclaimer:** AI-based deepfake predictions are probabilistic estimates generated from "
        "learned acoustic patterns and **do not constitute definitive forensic, legal, or "
        "biometric proof**. Always corroborate high-stakes authenticity decisions with independent verification."
    )


if __name__ == "__main__":
    main()
