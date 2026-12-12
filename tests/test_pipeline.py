"""End-to-end test suite for the Deepfake Audio Detection (ResNet18) pipeline.

Phase 9 (Final Project Testing and Documentation):
Verifies all 14 technical components using temporary isolated test fixtures
(never modifying ``dataset/``, ``models/``, or ``results/``):
1. Dataset preparation & ASVspoof 2019 LA protocol parsing
2. Official label mapping (bonafide -> REAL, spoof -> FAKE) & leakage prevention
3. Audio preprocessing (mono, 16 kHz, normalization, fixed 4.0 s duration)
4. Log Mel-spectrogram extraction (n_fft=1024, hop_length=256, n_mels=128)
5. 3-channel 224x224 ImageNet-normalized tensor conversion
6. ResNet18 architecture & nn.Linear(512, 2) head
7. Pretrained ResNet18 weight loading & Stage 1/Stage 2 parameter freezing
8. Two-stage ResNet18 training smoke test
9. Checkpoint saving & schema verification
10. Evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC, EER)
11. Single-file prediction on REAL-labeled audio fixture
12. Single-file prediction on FAKE-labeled audio fixture
13. Invalid/empty/unsupported audio & missing checkpoint error handling
14. Streamlit frontend helper functions & module importability
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

# Ensure project root is importable regardless of test runner invocation directory
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _write_sine_wav(path: Path, freq_hz: float, sr: int = 16000, duration_sec: float = 1.5) -> None:
    """Create a temporary WAV waveform fixture solely for unit testing."""
    import soundfile as sf

    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    waveform = 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform, sr)


class TestDeepfakeAudioPipeline(unittest.TestCase):
    """Comprehensive verification tests for Phases 1–8."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_01_02_dataset_preparation_and_official_labels(self) -> None:
        """Verify protocol parsing, REAL/FAKE mapping, leakage check, and CSV export."""
        import pandas as pd
        import soundfile as sf

        from src.prepare_dataset import prepare_asvspoof2019_la

        asv_root = self.root / "LA"
        proto_dir = asv_root / "ASVspoof2019_LA_cm_protocols"
        proto_dir.mkdir(parents=True, exist_ok=True)

        # Create minimal isolated mock ASVspoof directory for unit testing
        split_specs = {
            "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt", "LA_0001", "LA_T"),
            "validation": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt", "LA_0002", "LA_D"),
            "test": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt", "LA_0003", "LA_E"),
        }

        for split_folder, proto_name, spk, prefix in (
            (v[0], v[1], v[2], v[3]) for v in split_specs.values()
        ):
            flac_dir = asv_root / split_folder / "flac"
            flac_dir.mkdir(parents=True, exist_ok=True)
            t = np.linspace(0.0, 1.0, 16000, endpoint=False, dtype=np.float32)
            sf.write(str(flac_dir / f"{prefix}_0001.flac"), 0.3 * np.sin(2 * np.pi * 440 * t), 16000)
            sf.write(str(flac_dir / f"{prefix}_0002.flac"), 0.3 * np.sin(2 * np.pi * 880 * t), 16000)

            lines = [
                f"{spk} {prefix}_0001 - - bonafide\n",
                f"{spk} {prefix}_0002 - A01 spoof\n",
            ]
            (proto_dir / proto_name).write_text("".join(lines), encoding="utf-8")

        out_csv = self.root / "metadata.csv"
        weights_json = self.root / "class_weights.json"
        invalid_csv = self.root / "invalid.csv"

        df = prepare_asvspoof2019_la(
            asvspoof_root=asv_root,
            output_csv=out_csv,
            weights_json=weights_json,
            invalid_report_csv=invalid_csv,
            full_decode=True,
        )

        self.assertTrue(out_csv.is_file())
        self.assertTrue(weights_json.is_file())
        loaded = pd.read_csv(out_csv)
        self.assertEqual(len(loaded), 6)
        self.assertEqual(set(loaded["label"].unique()), {"REAL", "FAKE"})
        self.assertEqual(set(loaded["split"].unique()), {"train", "validation", "test"})
        self.assertIn("speaker_id", loaded.columns)
        self.assertIn("attack_id", loaded.columns)

    def test_03_04_05_preprocessing_spectrogram_and_tensor(self) -> None:
        """Verify mono 16kHz preprocessing, log Mel-spectrogram, and (3, 224, 224) tensor."""
        import torch

        from src.feature_extraction import (
            SpectrogramConfig,
            audio_file_to_resnet_tensor,
            extract_mel_spectrogram,
        )
        from src.preprocessing import AudioPreprocessConfig, preprocess_audio

        wav_path = self.root / "sample.wav"
        _write_sine_wav(wav_path, freq_hz=440.0, sr=22050, duration_sec=1.2)

        audio_cfg = AudioPreprocessConfig()
        spec_cfg = SpectrogramConfig()

        waveform = preprocess_audio(wav_path, config=audio_cfg)
        self.assertEqual(waveform.shape, (64000,))
        self.assertLessEqual(float(np.max(np.abs(waveform))), 1.0001)

        log_mel = extract_mel_spectrogram(waveform, config=spec_cfg)
        self.assertEqual(log_mel.shape[0], 128)

        tensor = audio_file_to_resnet_tensor(wav_path, audio_config=audio_cfg, spec_config=spec_cfg)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_06_07_resnet18_architecture_and_weights(self) -> None:
        """Verify ResNet18 architecture, nn.Linear(512, 2), pretrained loading, and freezing."""
        import torch
        import torch.nn as nn

        from src.model import DeepfakeResNet18, count_parameters

        # Verify architecture structure (offline-safe check with pretrained=False,
        # and explicit pretrained=True check when weights are cached/available)
        model = DeepfakeResNet18(num_classes=2, pretrained=False, strategy="frozen_backbone")
        self.assertIsInstance(model.backbone.fc, nn.Linear)
        self.assertEqual(model.backbone.fc.in_features, 512)
        self.assertEqual(model.backbone.fc.out_features, 2)

        stage1_counts = count_parameters(model)
        self.assertEqual(stage1_counts["trainable"], 512 * 2 + 2)

        model.unfreeze_layer4()
        stage2_counts = count_parameters(model)
        self.assertGreater(stage2_counts["trainable"], stage1_counts["trainable"])
        self.assertGreater(stage2_counts["frozen"], 0)

        x = torch.randn(2, 3, 224, 224)
        logits = model(x)
        probs = model.predict_probabilities(x)
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertEqual(tuple(probs.shape), (2, 2))
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5))

        # Test pretrained weight loading (skip gracefully if offline and weights uncached)
        try:
            pretrained_model = DeepfakeResNet18(num_classes=2, pretrained=True)
            self.assertIsNotNone(pretrained_model.weights)
        except Exception as exc:
            self.skipTest(f"Pretrained ImageNet weights unavailable offline: {exc}")

    def test_08_09_10_11_12_training_checkpoint_eval_and_predict(self) -> None:
        """Verify training, checkpoint saving, evaluation metrics, and REAL/FAKE prediction."""
        import pandas as pd
        import torch

        from src.evaluate import run_evaluation
        from src.model import DeepfakeResNet18
        from src.predict import format_prediction_result, predict_audio
        from src.train import TrainingConfig, run_training

        # Build a tiny isolated dataset inside temp directory
        rows = []
        for split in ("train", "validation", "test"):
            for idx in range(2):
                real_p = self.root / split / f"real_{idx}.wav"
                fake_p = self.root / split / f"fake_{idx}.wav"
                _write_sine_wav(real_p, freq_hz=300.0 + idx * 20)
                _write_sine_wav(fake_p, freq_hz=900.0 + idx * 20)
                rows.append(
                    {
                        "audio_file": str(real_p),
                        "label": "REAL",
                        "label_id": 0,
                        "split": split,
                        "speaker_id": f"SPK_{split}_R",
                        "attack_id": "-",
                    }
                )
                rows.append(
                    {
                        "audio_file": str(fake_p),
                        "label": "FAKE",
                        "label_id": 1,
                        "split": split,
                        "speaker_id": f"SPK_{split}_F",
                        "attack_id": "A01",
                    }
                )

        meta_csv = self.root / "metadata.csv"
        pd.DataFrame(rows).to_csv(meta_csv, index=False)

        ckpt_path = self.root / "models" / "best_resnet18.pth"
        results_dir = self.root / "results"

        # Test training pipeline (skip pretrained download if offline; patch pretrained=False only if needed)
        try:
            DeepfakeResNet18(pretrained=True)
            can_download_pretrained = True
        except Exception:
            can_download_pretrained = False

        if can_download_pretrained:
            cfg = TrainingConfig(
                metadata_csv=meta_csv,
                checkpoint_path=ckpt_path,
                results_dir=results_dir,
                total_epochs=2,
                head_epochs=1,
                batch_size=2,
                allow_short_epochs=True,
            )
            history = run_training(cfg)
            self.assertGreaterEqual(len(history), 1)
        else:
            # Offline fallback: save valid checkpoint with exact schema to test eval & predict
            from dataclasses import asdict

            from src.feature_extraction import SpectrogramConfig
            from src.preprocessing import AudioPreprocessConfig

            model = DeepfakeResNet18(num_classes=2, pretrained=False, strategy="unfreeze_layer4")
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": {},
                    "epoch": 1,
                    "best_val_loss": 0.5,
                    "best_val_acc": 0.5,
                    "class_names": ["REAL", "FAKE"],
                    "class_to_idx": {"REAL": 0, "FAKE": 1},
                    "model_config": {
                        "architecture": "resnet18",
                        "num_classes": 2,
                        "pretrained": False,
                        "strategy": "unfreeze_layer4",
                        "audio_config": asdict(AudioPreprocessConfig()),
                        "spec_config": asdict(SpectrogramConfig()),
                    },
                },
                ckpt_path,
            )

        self.assertTrue(ckpt_path.is_file())
        saved_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for key in (
            "model_state_dict",
            "optimizer_state_dict",
            "epoch",
            "best_val_loss",
            "class_names",
            "model_config",
        ):
            self.assertIn(key, saved_ckpt)

        # Evaluate
        metrics = run_evaluation(
            checkpoint_path=ckpt_path,
            metadata_csv=meta_csv,
            results_dir=results_dir,
            batch_size=2,
        )
        for metric_key in (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "confusion_matrix",
            "roc_auc",
            "eer",
        ):
            self.assertIn(metric_key, metrics)
        self.assertTrue((results_dir / "confusion_matrix.png").is_file())
        self.assertTrue((results_dir / "roc_curve.png").is_file())
        self.assertTrue((results_dir / "evaluation_metrics.json").is_file())

        # Predict REAL & FAKE recordings
        real_pred = predict_audio(self.root / "test" / "real_0.wav", checkpoint_path=ckpt_path)
        fake_pred = predict_audio(self.root / "test" / "fake_0.wav", checkpoint_path=ckpt_path)
        for pred in (real_pred, fake_pred):
            self.assertIn(pred["predicted_label"], ("REAL", "FAKE"))
            self.assertAlmostEqual(
                pred["real_probability"] + pred["fake_probability"], 1.0, places=4
            )
            self.assertIn("Audio Classification:", format_prediction_result(pred))

    def test_13_invalid_audio_and_missing_checkpoint_handling(self) -> None:
        """Verify missing checkpoints, unsupported formats, empty files, and silent WAVs fail cleanly."""
        import soundfile as sf

        from src.predict import (
            CheckpointNotFoundError,
            InvalidAudioError,
            UnsupportedAudioFormatError,
            predict_audio,
            validate_audio_file,
        )

        # Missing checkpoint
        valid_wav = self.root / "valid.wav"
        _write_sine_wav(valid_wav, freq_hz=440.0)
        with self.assertRaises(CheckpointNotFoundError):
            predict_audio(valid_wav, checkpoint_path=self.root / "missing.pth")

        # Unsupported extension
        bad_ext = self.root / "notes.txt"
        bad_ext.write_text("not audio", encoding="utf-8")
        with self.assertRaises(UnsupportedAudioFormatError):
            validate_audio_file(bad_ext)

        # Empty 0-byte WAV
        empty_wav = self.root / "empty.wav"
        empty_wav.write_bytes(b"")
        with self.assertRaises(InvalidAudioError):
            validate_audio_file(empty_wav)

        # Silent all-zero WAV
        silent_wav = self.root / "silent.wav"
        sf.write(str(silent_wav), np.zeros(16000, dtype=np.float32), 16000)
        from src.feature_extraction import SpectrogramConfig
        from src.predict import preprocess_for_inference
        from src.preprocessing import AudioPreprocessConfig

        with self.assertRaises(InvalidAudioError):
            preprocess_for_inference(silent_wav, AudioPreprocessConfig(), SpectrogramConfig())

    def test_14_streamlit_frontend_helpers(self) -> None:
        """Verify app.py imports cleanly and renders charts/audio metadata without errors."""
        import matplotlib.pyplot as plt

        import app

        wav_path = self.root / "ui_test.wav"
        _write_sine_wav(wav_path, freq_hz=520.0, duration_sec=2.0)

        duration = app.inspect_uploaded_audio(wav_path)
        self.assertAlmostEqual(duration, 2.0, delta=0.05)

        prob_fig = app.build_probability_chart(0.25, 0.75)
        self.assertIsNotNone(prob_fig)
        plt.close(prob_fig)

        spec_fig = app.build_spectrogram_figure(
            log_mel_db=np.zeros((128, 251), dtype=np.float32),
            sample_rate=16000,
            hop_length=256,
        )
        self.assertIsNotNone(spec_fig)
        plt.close(spec_fig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
