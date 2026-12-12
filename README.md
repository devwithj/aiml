# 1. Project Title

**AI-Powered Deepfake Audio Detection and Authenticity Verification System**  
*(Using Pretrained ResNet18 CNN with Two-Stage Transfer Learning in PyTorch)*

---

# 2. Problem Statement

Recent advances in neural Text-to-Speech (TTS) and Voice Conversion (VC) allow malicious actors to synthesize highly realistic human voices from only a few seconds of reference speech. Because human listeners and legacy speaker verification systems often fail to distinguish genuine speech from synthetic audio, organizations face growing risks of voice-cloning fraud, impersonation, and media misinformation. There is a clear need for an automated, reproducible deep learning system that verifies audio authenticity using acoustic time–frequency representations.

---

# 3. Abstract

This project presents an end-to-end **Deepfake Audio Detection and Authenticity Verification System** built with **PyTorch** and a **Pretrained ResNet18 Convolutional Neural Network (CNN)** trained on the **ASVspoof 2019 Logical Access (LA)** benchmark. Raw audio recordings are standardized to mono at 16,000 Hz, amplitude-normalized, aligned to a fixed 4.0-second duration, and transformed via **Librosa** into 128-band log Mel-spectrograms resized into 3-channel `224 × 224` ImageNet-normalized tensors. Using a two-stage transfer learning strategy—first training a replaced `nn.Linear(512, 2)` classification head with a frozen backbone, then fine-tuning ResNet18 `layer4` at `lr = 0.0001`—the model classifies recordings as **`REAL`** (bonafide human speech) or **`FAKE`** (spoofed/synthetic speech) with Softmax confidence scores, evaluated using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Equal Error Rate (EER), and deployed through an interactive **Streamlit** web application.

---

# 4. Objectives

1. Prepare and validate the official **ASVspoof 2019 Logical Access (LA)** dataset using its countermeasure protocol files without label invention or split leakage.
2. Design a deterministic, shared **Librosa + PyTorch** audio preprocessing and log Mel-spectrogram feature extraction pipeline used identically across training, evaluation, and inference.
3. Implement a **Pretrained ResNet18 CNN** (`ResNet18_Weights.DEFAULT`) adapted for binary speech authenticity verification (`REAL` vs. `FAKE`).
4. Train the model using **two-stage transfer learning**, class-imbalance mitigation (`WeightedRandomSampler` / weighted `CrossEntropyLoss`), `ReduceLROnPlateau`, and `EarlyStopping`.
5. Evaluate generalization on the unseen official ASVspoof evaluation split using standard classification metrics, Seaborn confusion matrices, Matplotlib ROC curves, and **Equal Error Rate (EER)**.
6. Provide both a CLI prediction tool (`src/predict.py`) and an interactive **Streamlit** dashboard (`app.py`) supporting CPU and CUDA GPU execution.

---

# 5. Applications

- **Banking & Call-Center Security:** Screening voice authentication calls against synthetic voice-cloning attacks.
- **Media & Journalism Verification:** Assisting fact-checkers in assessing whether leaked or viral audio clips show signs of AI synthesis.
- **Enterprise Executive Fraud Prevention:** Flagging suspicious voice memos or authorization requests.
- **Academic & Research Benchmarking:** Serving as a clean, modular PyTorch baseline for audio anti-spoofing studies.

---

# 6. System Architecture

```text
  +--------------------------+
  |   Audio Input (.flac/.wav)|
  +------------+-------------+
               |
               v
  +--------------------------+
  |  Audio Preprocessing     |  Mono, 16,000 Hz, Peak Norm,
  |  (src/preprocessing.py)  |  Fixed 4.0s (64,000 samples)
  +------------+-------------+
               |
               v
  +--------------------------+
  |  Mel-Spectrogram Feature |  n_fft=1024, hop_length=256,
  |  Extraction              |  n_mels=128, power_to_db,
  |  (src/feature_extraction)|  3x224x224 + ImageNet Norm
  +------------+-------------+
               |
               v
  +--------------------------+
  |  Pretrained ResNet18 CNN |  Stage 1: Frozen Backbone + fc
  |  (src/model.py)          |  Stage 2: Fine-Tune layer4 + fc
  +------------+-------------+
               |
               v
  +--------------------------+
  |  Softmax Classification  |  Class 0: REAL (bonafide)
  |  & Evaluation / UI       |  Class 1: FAKE (spoof)
  +--------------------------+
```

### Project Directory Layout

```text
deepfake-audio-detection/
├── dataset/
│   ├── train/{real,fake}/
│   ├── validation/{real,fake}/
│   └── test/{real,fake}/
├── models/                       # Saved checkpoint: models/best_resnet18.pth
├── results/                      # History CSV/JSON, confusion matrix, ROC curve, plots
├── src/
│   ├── __init__.py
│   ├── prepare_dataset.py        # ASVspoof 2019 LA protocol parser & integrity checker
│   ├── data_loader.py            # PyTorch Dataset, DataLoader, safe_collate_fn, sampler
│   ├── preprocessing.py          # Librosa mono 16 kHz audio standardization
│   ├── feature_extraction.py     # Log Mel-spectrogram -> (3, 224, 224) tensor + plots
│   ├── model.py                  # Pretrained ResNet18 CNN + CUDA/CPU device selection
│   ├── train.py                  # Two-stage training loop, EarlyStopping, checkpointing
│   ├── evaluate.py               # Test evaluation, Seaborn CM, ROC-AUC & EER
│   └── predict.py                # Single-file WAV inference & error handling
├── tests/
│   └── test_pipeline.py          # Automated verification suite (Phases 1–8)
├── train_and_evaluate_colab.ipynb # Ready-to-run Colab/Kaggle GPU training notebook
├── app.py                        # Streamlit web application
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 7. Technology Stack

| Component | Technology |
| :--- | :--- |
| Programming Language | Python |
| Deep Learning Framework | PyTorch, Torchvision |
| CNN Backbone | Pretrained ResNet18 (`ResNet18_Weights.DEFAULT`) |
| Audio Processing | Librosa, SoundFile, SciPy |
| Data Handling | NumPy, Pandas |
| Evaluation & Metrics | Scikit-learn |
| Visualization | Matplotlib, Seaborn, Pillow |
| Web Frontend | Streamlit |

---

# 8. Dataset Description

This system uses the official **ASVspoof 2019 Logical Access (LA)** dataset hosted by the University of Edinburgh DataShare (`https://datashare.ed.ac.uk/handle/10283/3336`, file `LA.zip`).

- **Official Split Separation (No Mixing / No Leakage):**
  - `ASVspoof2019_LA_train/flac/*.flac` + `ASVspoof2019.LA.cm.train.trn.txt` $\rightarrow$ **`train`**
  - `ASVspoof2019_LA_dev/flac/*.flac` + `ASVspoof2019.LA.cm.dev.trl.txt` $\rightarrow$ **`validation`**
  - `ASVspoof2019_LA_eval/flac/*.flac` + `ASVspoof2019.LA.cm.eval.trl.txt` $\rightarrow$ **`test`**
- **Protocol Format (5 columns):** `SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY`
- **Label Mapping:**
  - `bonafide` $\rightarrow$ **`REAL`** (`label_id = 0`)
  - `spoof` $\rightarrow$ **`FAKE`** (`label_id = 1`, attack IDs `A01`–`A19`)
- **Class Imbalance Handling:** Because spoofed utterances significantly outnumber genuine utterances (~9:1), `src/prepare_dataset.py` exports training-only balanced weights (`dataset/class_weights.json`) and `src/data_loader.py` uses `WeightedRandomSampler` strictly on the `train` split without synthesizing fake "real" data or altering `validation`/`test`.

---

# 9. Audio Preprocessing

Implemented in [src/preprocessing.py](file:///c:/Users/JUBI/OneDrive/Desktop/aiml2.o/deepfake-audio-detection/src/preprocessing.py) (`AudioPreprocessConfig`):
1. **Audio Loading & Mono Conversion:** Loaded via `librosa.load(..., sr=16000, mono=True)`.
2. **Resampling:** Standardized to **16,000 Hz**.
3. **Corruption & Silence Checks:** Rejects missing, 0-byte, unreadable, or non-finite waveforms (`AudioProcessingError`).
4. **Peak Amplitude Normalization:** Scales waveform into `[-1.0, 1.0]` by dividing by maximum absolute amplitude.
5. **Fixed-Duration Alignment:** Enforces a consistent **4.0-second** (`64,000` samples) length via deterministic truncation or zero-padding.

---

# 10. Mel-Spectrogram Feature Extraction

Implemented in [src/feature_extraction.py](file:///c:/Users/JUBI/OneDrive/Desktop/aiml2.o/deepfake-audio-detection/src/feature_extraction.py) (`SpectrogramConfig`):
1. **Power Mel-Spectrogram:** `librosa.feature.melspectrogram` with `n_fft=1024`, `hop_length=256`, `n_mels=128`.
2. **Log Scale Conversion:** `librosa.power_to_db(..., ref=np.max, top_db=80.0)`.
3. **Consistent Min-Max Scaling:** Normalizes each log Mel-spectrogram into `[0.0, 1.0]`.
4. **3-Channel Resizing:** Expands `(1, H, W)` to `(3, H, W)` and bilinearly resizes to **`224 × 224`**.
5. **ImageNet Normalization:** Normalizes with `mean=[0.485, 0.456, 0.406]` and `std=[0.229, 0.224, 0.225]` so tensors match ResNet18's pretrained distribution identically across training and inference.

---

# 11. ResNet18 CNN Architecture

Implemented in [src/model.py](file:///c:/Users/JUBI/OneDrive/Desktop/aiml2.o/deepfake-audio-detection/src/model.py) (`DeepfakeResNet18`):
- **Backbone:** `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` consisting of `conv1`, `bn1`, `maxpool`, four residual stages (`layer1`–`layer4` built from two `BasicBlock` skip-connection blocks each), and `avgpool`.
- **Residual Connections:** Each block computes $y = F(x, W) + x$, letting gradients flow cleanly through shortcut paths while learning subtle spectral artifacts.
- **Classifier Head Replacement:** Replaces the original 1,000-class ImageNet head (`fc.in_features = 512`) with **`nn.Linear(512, 2)`** for binary classification (`0 = REAL`, `1 = FAKE`).

---

# 12. Transfer Learning Explanation

Instead of training an 11M+ parameter CNN from scratch on audio spectrograms, **transfer learning** reuses ImageNet-pretrained convolutional filters (`conv1`–`layer3`) that already excel at detecting edges, textures, and frequency-band contours:
- **Stage 1 (`frozen_backbone`):** Freezes all convolutional layers and trains only `nn.Linear(512, 2)` (`1,026` parameters) so random initial classifier gradients do not corrupt pretrained feature extractors.
- **Stage 2 (`unfreeze_layer4`):** Keeps early layers frozen and selectively unfreezes `layer4` + `fc` so high-level representations adapt specifically to TTS/VC spoofing artifacts.

---

# 13. Model Training Procedure

Implemented in [src/train.py](file:///c:/Users/JUBI/OneDrive/Desktop/aiml2.o/deepfake-audio-detection/src/train.py):
- **Splits Used:** Strictly `train` and `validation` (official `test` split is never touched).
- **Loss & Optimizer:** `CrossEntropyLoss` + `Adam` optimizer (`head_lr=1e-3` in Stage 1; `finetune_lr=0.0001` in Stage 2).
- **Epochs & Memory-Safe Batching:** Configurable epochs (default `8`: `2` head + `6` `layer4` fine-tuning for CPU efficiency, or `15–25`) and RAM/VRAM-aware batch size (`8` or `16`).
- **Scheduling & Early Stopping:** `ReduceLROnPlateau` halves LR on validation loss plateaus; `EarlyStopping` stops Stage 2 if `val_loss` stops improving.
- **Checkpoint Saving:** Saves best `val_loss` checkpoint to `models/best_resnet18.pth` along with optimizer state, epoch, class names, and configs, plus CSV/JSON history and loss/accuracy plots in `results/`.

---

# 14. Evaluation Metrics

Implemented in [src/evaluate.py](file:///c:/Users/JUBI/OneDrive/Desktop/aiml2.o/deepfake-audio-detection/src/evaluate.py):
- **Accuracy, Precision, Recall, F1-Score:** Computed overall (macro & weighted) and per class (`REAL` and `FAKE`).
- **Confusion Matrix (Seaborn):** Breaks predictions into:
  - **TP** (`FAKE` detected as `FAKE`), **TN** (`REAL` verified as `REAL`)
  - **FP / False Rejection** (`REAL` rejected as `FAKE` $\rightarrow$ **FRR**)
  - **FN / False Acceptance** (`FAKE` accepted as `REAL` $\rightarrow$ **FAR**)
- **ROC Curve, ROC-AUC & Equal Error Rate (EER):** Plots TPR vs. FPR and locates the operating threshold where $\text{FAR} = \text{FRR}$.

---

# 15. Actual Experimental Results

Observed experimental results from training **Pretrained ResNet18** for **8 epochs** (`2` frozen-backbone head epochs + `6` `layer4` fine-tuning epochs at `lr=0.0001`, `batch_size=16`, CPU) on the provided `data/raw/for-2sec` dataset (`1,400` train / `300` validation / `300` test, balanced 50% `REAL` / 50% `FAKE`), stored in [results/evaluation_metrics.json](results/evaluation_metrics.json) and [results/training_history.csv](results/training_history.csv):

| Metric | Observed Value |
| :--- | :--- |
| Best Validation Epoch | Epoch 8 (`val_loss = 0.0312`, `val_acc = 98.33%`) |
| Training Accuracy (Epoch 8) | `98.93%` (`train_loss = 0.0248`) |
| Test Evaluation Accuracy | `98.33%` (`295 / 300` correct) |
| Macro Precision | `98.34%` (`REAL: 98.66%`, `FAKE: 98.01%`) |
| Macro Recall | `98.33%` (`REAL: 98.00%`, `FAKE: 98.67%`) |
| Macro F1-Score | `98.33%` (`REAL: 98.33%`, `FAKE: 98.34%`) |
| ROC-AUC Score | `0.9983` |
| Equal Error Rate (EER) | `2.00%` (`threshold = 0.5239`) |
| Confusion Matrix (`[TN, FP] / [FN, TP]`) | `[[147, 3], [2, 148]]` (`FAR = 1.33%`, `FRR = 2.00%`) |
| Fit Assessment | Well-fitted (`train - val = 0.60%`, `val - test = 0.00%`) |

---

# 16. Screenshots

Once you execute the pipeline scripts, generated visual outputs are saved automatically to `results/`:
- Waveform & Log Mel-Spectrogram Comparison: `results/real_vs_fake_spectrograms.png` (`python -m src.feature_extraction`)
- Training & Validation Loss Curve: `results/training_loss_curve.png` (`python -m src.train`)
- Training & Validation Accuracy Curve: `results/training_accuracy_curve.png` (`python -m src.train`)
- Seaborn Confusion Matrix: `results/confusion_matrix.png` (`python -m src.evaluate`)
- Matplotlib ROC Curve + EER: `results/roc_curve.png` (`python -m src.evaluate`)
- Streamlit Web UI (`streamlit run app.py`): Take a screenshot of the browser dashboard after clicking `ANALYZE AUDIO`.

---

# 17. Installation Instructions

> **Python Compatibility Note:** PyTorch, Librosa, and Streamlit wheels are widely supported on **Python 3.10 – 3.12** (check [pytorch.org](https://pytorch.org/get-started/locally/) if using Python 3.13/3.14 or CUDA GPUs).

1. **Navigate to the project directory:**
   ```powershell
   cd deepfake-audio-detection
   ```
2. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate`)*
3. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

# 18. Execution Instructions (Complete Step-by-Step Guide)

Run all commands from inside `deepfake-audio-detection/` with your virtual environment activated:

1. **Download & Extract ASVspoof 2019 LA:**
   Download `LA.zip` from `https://datashare.ed.ac.uk/handle/10283/3336` and extract it to e.g. `dataset/raw/LA/` (ignored by `.gitignore`).
2. **Prepare Dataset & Verify Audio Integrity (Phase 2):**
   ```powershell
   python -m src.prepare_dataset --asvspoof-root "dataset/raw/LA"
   ```
3. **Visualize REAL vs. FAKE Waveforms & Mel-Spectrograms (Phase 3):**
   ```powershell
   python -m src.feature_extraction --metadata dataset/metadata.csv
   ```
4. **Inspect Pretrained ResNet18 Architecture & Parameter Counts (Phase 4):**
   ```powershell
   python -m src.model
   ```
5. **Train ResNet18 with Two-Stage Transfer Learning (Phase 5):**
   ```powershell
   python -m src.train --epochs 8 --head-epochs 2 --finetune-lr 0.0001
   ```
   > **Tip (GPU Training on Google Colab / Kaggle):** If your local machine has no CUDA GPU or slow DataShare downloads, open [train_and_evaluate_colab.ipynb](train_and_evaluate_colab.ipynb) in Google Colab (T4 GPU) or Kaggle, run all cells to train 8 epochs + evaluate on the full ASVspoof 2019 LA dataset, download `trained_outputs.zip`, and extract `models/` + `results/` back into `deepfake-audio-detection/`.
6. **Evaluate on Official ASVspoof Evaluation Split (Phase 6):**
   ```powershell
   python -m src.evaluate --checkpoint-path models/best_resnet18.pth --metadata-csv dataset/metadata.csv
   ```
7. **Run Single-Audio Prediction via CLI (Phase 7):**
   ```powershell
   python -m src.predict --audio path\to\sample.wav --checkpoint-path models/best_resnet18.pth
   ```
8. **Launch the Streamlit Web Application (Phase 8):**
   ```powershell
   streamlit run app.py
   ```
9. **Run Automated Verification Tests (Phase 9):**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

# 19. Limitations

1. **ASVspoof 2019 Domain Scope:** Attacks (`A01`–`A19`) represent 2019-era TTS/VC systems; newer zero-shot neural voice cloners and diffusion audio models are unseen during training.
2. **Acoustic & Channel Sensitivity:** Studio-clean English recordings may not generalize perfectly to noisy environments, telephony/social-media compression (MP3/AAC/Opus), or non-English speech.
3. **Fixed 4-Second Window:** Recordings longer than 4.0 seconds are evaluated on their first 4.0 seconds; localized manipulations occurring later in long audio clips may be missed.
4. **Probabilistic Decision Nature:** Predictions are statistical estimates and **not definitive forensic or legal proof**.

---

# 20. Future Enhancements

- **Sliding-Window / Multi-Crop Inference:** Aggregate predictions across overlapping 4-second windows for long recordings.
- **Cross-Dataset Generalization & Augmentation:** Incorporate ASVspoof 2021 / In-the-Wild datasets and codec/noise augmentation (SpecAugment, RIR, MP3 compression simulation).
- **Explainability (Grad-CAM):** Overlay ResNet18 `layer4` Grad-CAM heatmaps onto Mel-spectrograms in the Streamlit UI to highlight suspicious frequency bands.
- **REST API Deployment:** Package `src/predict.py` behind a FastAPI microservice alongside the Streamlit interface.
