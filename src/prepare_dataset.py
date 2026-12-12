"""ASVspoof 2019 Logical Access (LA) Dataset Preparation Script.

Phase 2 (Dataset Collection and Preparation):
- Parses official ASVspoof 2019 LA countermeasure protocol files (train, dev, eval)
  without random label assignment or synthetic sample generation.
- Maps official splits cleanly without mixing or leakage:
    * train -> train
    * dev   -> validation
    * eval  -> test
- Maps protocol keys strictly:
    * bonafide -> REAL (label_id = 0)
    * spoof    -> FAKE (label_id = 1)
- Verifies every audio file for existence and corruption.
- Checks for file-level and speaker-level data leakage across splits.
- Exports clean metadata CSV (audio_file, label, split, speaker_id, attack_id, ...).
- Computes balanced class weights on the training split only to handle class imbalance.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

# Strict label mapping from official ASVspoof 2019 LA protocol KEY
PROTOCOL_KEY_TO_LABEL: Dict[str, str] = {
    "bonafide": "REAL",
    "spoof": "FAKE",
}

LABEL_TO_ID: Dict[str, int] = {
    "REAL": 0,
    "FAKE": 1,
}

# Official ASVspoof 2019 LA split mapping (train -> train, dev -> validation, eval -> test)
ASVSPOOF_LA_SPLITS: Dict[str, Dict[str, object]] = {
    "train": {
        "protocol_file": "ASVspoof2019.LA.cm.train.trn.txt",
        "audio_subdir": Path("ASVspoof2019_LA_train") / "flac",
    },
    "validation": {
        "protocol_file": "ASVspoof2019.LA.cm.dev.trl.txt",
        "audio_subdir": Path("ASVspoof2019_LA_dev") / "flac",
    },
    "test": {
        "protocol_file": "ASVspoof2019.LA.cm.eval.trl.txt",
        "audio_subdir": Path("ASVspoof2019_LA_eval") / "flac",
    },
}


def resolve_protocol_dir(asvspoof_root: Path) -> Path:
    """Locate the official ASVspoof2019_LA_cm_protocols directory."""
    candidates = [
        asvspoof_root / "ASVspoof2019_LA_cm_protocols",
        asvspoof_root / "LA" / "ASVspoof2019_LA_cm_protocols",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find 'ASVspoof2019_LA_cm_protocols' under: {asvspoof_root}"
    )


def resolve_dataset_base_dir(asvspoof_root: Path) -> Path:
    """Return the directory containing ASVspoof2019_LA_cm_protocols and split folders."""
    if (asvspoof_root / "ASVspoof2019_LA_cm_protocols").is_dir():
        return asvspoof_root
    if (asvspoof_root / "LA" / "ASVspoof2019_LA_cm_protocols").is_dir():
        return asvspoof_root / "LA"
    raise FileNotFoundError(
        f"Invalid ASVspoof 2019 LA root directory: {asvspoof_root}. "
        "Expected 'ASVspoof2019_LA_cm_protocols' and 'ASVspoof2019_LA_*' folders."
    )


def parse_protocol_file(
    protocol_path: Path,
    audio_dir: Path,
    split_name: str,
) -> List[Dict[str, str]]:
    """Parse an official ASVspoof 2019 LA protocol file.

    Official 5-column format:
        SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY

    Args:
        protocol_path: Path to the protocol ``.txt`` file.
        audio_dir: Directory containing ``.flac`` audio files for this split.
        split_name: Target project split (``train``, ``validation``, or ``test``).

    Returns:
        List of parsed trial dictionaries.
    """
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

    records: List[Dict[str, str]] = []
    with protocol_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Malformed protocol line {line_num} in {protocol_path.name}: "
                    f"expected 5 columns, got {len(parts)} -> {stripped!r}"
                )

            speaker_id, utterance_id, _unused_env, attack_id, key = parts
            if key not in PROTOCOL_KEY_TO_LABEL:
                raise ValueError(
                    f"Unexpected protocol key {key!r} at line {line_num} in "
                    f"{protocol_path.name}. Expected 'bonafide' or 'spoof'."
                )

            label = PROTOCOL_KEY_TO_LABEL[key]
            audio_path = (audio_dir / f"{utterance_id}.flac").resolve()

            records.append(
                {
                    "audio_file": str(audio_path),
                    "utterance_id": utterance_id,
                    "label": label,
                    "label_id": str(LABEL_TO_ID[label]),
                    "split": split_name,
                    "speaker_id": speaker_id,
                    "attack_id": attack_id,
                }
            )

    return records


def verify_audio_file(
    audio_path: Path,
    full_decode: bool = True,
) -> Tuple[bool, str, Optional[float], Optional[int], str]:
    """Verify that an audio file exists, is non-empty, and decodes cleanly.

    Returns:
        Tuple of ``(is_valid, status, duration_sec, sample_rate, error_message)``.
        ``status`` is one of ``'valid'``, ``'missing'``, or ``'corrupted'``.
    """
    if not audio_path.is_file():
        return False, "missing", None, None, "File does not exist"

    try:
        if audio_path.stat().st_size == 0:
            return False, "corrupted", None, None, "Zero-byte audio file"

        info = sf.info(str(audio_path))
        if info.frames <= 0 or info.samplerate <= 0:
            return False, "corrupted", None, None, "Invalid frame count or sample rate"

        if full_decode:
            samples, sample_rate = sf.read(str(audio_path), dtype="float32")
            if samples.size == 0 or not np.isfinite(samples).all():
                return (
                    False,
                    "corrupted",
                    None,
                    None,
                    "Empty waveform or non-finite samples detected",
                )
            duration_sec = float(len(samples) / sample_rate)
            return True, "valid", duration_sec, int(sample_rate), ""

        duration_sec = float(info.frames / info.samplerate)
        return True, "valid", duration_sec, int(info.samplerate), ""
    except Exception as exc:  # noqa: BLE001
        return False, "corrupted", None, None, str(exc)


def check_data_leakage(df: pd.DataFrame) -> Dict[str, int]:
    """Check for file-level and speaker-level overlap across splits.

    Raises:
        ValueError: If any audio file or utterance ID appears in multiple splits.
    """
    split_names = ["train", "validation", "test"]
    split_frames = {s: df[df["split"] == s] for s in split_names}

    file_sets = {s: set(frame["audio_file"]) for s, frame in split_frames.items()}
    utt_sets = {s: set(frame["utterance_id"]) for s, frame in split_frames.items()}
    spk_sets = {s: set(frame["speaker_id"]) for s, frame in split_frames.items()}

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    speaker_overlaps = 0

    for left, right in pairs:
        shared_files = file_sets[left] & file_sets[right]
        if shared_files:
            raise ValueError(
                f"Data leakage detected: {len(shared_files)} shared audio files "
                f"between '{left}' and '{right}'."
            )

        shared_utts = utt_sets[left] & utt_sets[right]
        if shared_utts:
            raise ValueError(
                f"Data leakage detected: {len(shared_utts)} shared utterance IDs "
                f"between '{left}' and '{right}'."
            )

        shared_speakers = spk_sets[left] & spk_sets[right]
        if shared_speakers:
            speaker_overlaps += len(shared_speakers)
            print(
                f"[WARNING] {len(shared_speakers)} shared speaker IDs found between "
                f"'{left}' and '{right}'."
            )

    return {
        "file_overlaps": 0,
        "utterance_overlaps": 0,
        "speaker_overlaps": speaker_overlaps,
    }


def compute_training_class_weights(train_df: pd.DataFrame) -> Dict[str, object]:
    """Compute balanced class weights from the training split only.

    Uses inverse class frequency weighting (no synthetic data generation and no
    modification of validation/test splits).
    """
    if train_df.empty:
        raise ValueError("Training split is empty; cannot compute class weights.")

    y_train = train_df["label_id"].astype(int).to_numpy()
    classes = np.array([LABEL_TO_ID["REAL"], LABEL_TO_ID["FAKE"]], dtype=int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)

    real_count = int((y_train == LABEL_TO_ID["REAL"]).sum())
    fake_count = int((y_train == LABEL_TO_ID["FAKE"]).sum())

    return {
        "label_mapping": LABEL_TO_ID,
        "train_counts": {
            "REAL": real_count,
            "FAKE": fake_count,
            "total": real_count + fake_count,
        },
        "class_weights": {
            "0": float(weights[0]),  # REAL
            "1": float(weights[1]),  # FAKE
        },
        "imbalance_ratio_fake_to_real": (
            round(fake_count / real_count, 4) if real_count > 0 else None
        ),
        "strategy": (
            "Use PyTorch CrossEntropyLoss(weight=...) and/or WeightedRandomSampler "
            "on the training split only."
        ),
    }


def print_split_summary(df: pd.DataFrame) -> None:
    """Display REAL vs. FAKE sample counts and class balance per split."""
    print("\n=== ASVspoof 2019 LA Split Distribution ===")
    print(f"{'Split':<12} {'REAL':>10} {'FAKE':>10} {'Total':>10} {'REAL %':>10} {'FAKE:REAL':>12}")
    print("-" * 68)

    for split_name in ["train", "validation", "test"]:
        subset = df[df["split"] == split_name]
        real_cnt = int((subset["label"] == "REAL").sum())
        fake_cnt = int((subset["label"] == "FAKE").sum())
        total_cnt = len(subset)
        real_pct = (100.0 * real_cnt / total_cnt) if total_cnt > 0 else 0.0
        ratio = f"{fake_cnt / real_cnt:.2f}:1" if real_cnt > 0 else "N/A"
        print(
            f"{split_name:<12} {real_cnt:>10,} {fake_cnt:>10,} "
            f"{total_cnt:>10,} {real_pct:>9.2f}% {ratio:>12}"
        )


def prepare_asvspoof2019_la(
    asvspoof_root: Path,
    output_csv: Path,
    weights_json: Path,
    invalid_report_csv: Path,
    full_decode: bool = True,
) -> pd.DataFrame:
    """Run full ASVspoof 2019 LA protocol parsing, verification, and CSV export."""
    base_dir = resolve_dataset_base_dir(asvspoof_root)
    protocol_dir = resolve_protocol_dir(base_dir)

    all_records: List[Dict[str, str]] = []
    for split_name, spec in ASVSPOOF_LA_SPLITS.items():
        protocol_path = protocol_dir / str(spec["protocol_file"])
        audio_dir = base_dir / Path(spec["audio_subdir"])
        split_records = parse_protocol_file(protocol_path, audio_dir, split_name)
        all_records.extend(split_records)
        print(f"[INFO] Parsed {len(split_records):,} trials from {protocol_path.name} -> '{split_name}'")

    valid_rows: List[Dict[str, object]] = []
    invalid_rows: List[Dict[str, object]] = []

    print(f"\n[INFO] Verifying {len(all_records):,} audio files (full_decode={full_decode})...")
    for record in tqdm(all_records, desc="Verifying audio", unit="file"):
        audio_path = Path(record["audio_file"])
        is_valid, status, duration_sec, sample_rate, error_msg = verify_audio_file(
            audio_path, full_decode=full_decode
        )
        if is_valid:
            valid_rows.append(
                {
                    "audio_file": record["audio_file"],
                    "label": record["label"],
                    "label_id": int(record["label_id"]),
                    "split": record["split"],
                    "speaker_id": record["speaker_id"],
                    "attack_id": record["attack_id"],
                    "utterance_id": record["utterance_id"],
                    "sample_rate": sample_rate,
                    "duration_sec": round(duration_sec, 4) if duration_sec is not None else None,
                }
            )
        else:
            invalid_rows.append(
                {
                    "audio_file": record["audio_file"],
                    "label": record["label"],
                    "split": record["split"],
                    "speaker_id": record["speaker_id"],
                    "attack_id": record["attack_id"],
                    "status": status,
                    "error": error_msg,
                }
            )

    valid_df = pd.DataFrame(valid_rows)
    if valid_df.empty:
        raise RuntimeError("No valid audio files found after verification.")

    leakage_stats = check_data_leakage(valid_df)
    print(
        f"\n[INFO] Leakage check passed — file overlaps: {leakage_stats['file_overlaps']}, "
        f"utterance overlaps: {leakage_stats['utterance_overlaps']}, "
        f"speaker overlaps: {leakage_stats['speaker_overlaps']}"
    )

    print_split_summary(valid_df)

    missing_cnt = sum(1 for row in invalid_rows if row["status"] == "missing")
    corrupt_cnt = sum(1 for row in invalid_rows if row["status"] == "corrupted")
    print(f"\n[INFO] Missing audio files:   {missing_cnt:,}")
    print(f"[INFO] Corrupted audio files: {corrupt_cnt:,}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    export_columns = [
        "audio_file",
        "label",
        "label_id",
        "split",
        "speaker_id",
        "attack_id",
        "sample_rate",
        "duration_sec",
    ]
    valid_df[export_columns].to_csv(output_csv, index=False)
    print(f"[INFO] Saved verified metadata CSV to: {output_csv}")

    if invalid_rows:
        invalid_report_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(invalid_rows).to_csv(invalid_report_csv, index=False)
        print(f"[WARNING] Saved missing/corrupted report to: {invalid_report_csv}")

    train_df = valid_df[valid_df["split"] == "train"]
    class_weight_info = compute_training_class_weights(train_df)
    weights_json.parent.mkdir(parents=True, exist_ok=True)
    with weights_json.open("w", encoding="utf-8") as handle:
        json.dump(class_weight_info, handle, indent=2)
    print(f"[INFO] Saved training class weights to: {weights_json}")
    print(
        "[INFO] Balanced training class weights — "
        f"REAL (0): {class_weight_info['class_weights']['0']:.4f}, "
        f"FAKE (1): {class_weight_info['class_weights']['1']:.4f}"
    )

    return valid_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ASVspoof 2019 LA metadata CSV and verify audio integrity."
    )
    parser.add_argument(
        "--asvspoof-root",
        type=Path,
        required=True,
        help="Path to the extracted ASVspoof 2019 LA dataset directory.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("dataset/metadata.csv"),
        help="Destination path for the verified metadata CSV.",
    )
    parser.add_argument(
        "--weights-json",
        type=Path,
        default=Path("dataset/class_weights.json"),
        help="Destination path for balanced training class weights JSON.",
    )
    parser.add_argument(
        "--invalid-report-csv",
        type=Path,
        default=Path("dataset/invalid_audio_report.csv"),
        help="Destination path for missing/corrupted audio file report.",
    )
    parser.add_argument(
        "--header-only",
        action="store_true",
        help="Verify FLAC headers only instead of decoding full waveforms.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_asvspoof2019_la(
        asvspoof_root=args.asvspoof_root,
        output_csv=args.output_csv,
        weights_json=args.weights_json,
        invalid_report_csv=args.invalid_report_csv,
        full_decode=not args.header_only,
    )
