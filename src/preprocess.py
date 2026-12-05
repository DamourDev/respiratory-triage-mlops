import argparse
import logging
from pathlib import Path

import librosa
import numpy as np

from src.config import (
    FIXED_DURATION_SEC,
    HOP_LENGTH,
    N_FFT,
    N_MFCC,
    PROCESSED_DATA_DIR,
    SAMPLE_DATA_DIR,
    TARGET_SAMPLE_RATE,
    TOP_DB_TRIM,
)
from src.inspect_audio import AudioInspector

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Standardizes WAV audio and extracts fixed-length 80-D MFCC feature vectors."""

    def __init__(
        self,
        target_sr: int = TARGET_SAMPLE_RATE,
        fixed_duration: float = FIXED_DURATION_SEC,
        n_mfcc: int = N_MFCC,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        top_db: int = TOP_DB_TRIM,
    ) -> None:
        self.target_sr = target_sr
        self.fixed_duration = fixed_duration
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.top_db = top_db
        self.target_samples = int(self.target_sr * self.fixed_duration)

    def _pad_or_crop(self, waveform: np.ndarray) -> np.ndarray:
        """Pad short clips with zeros or center-crop long clips to exact target length."""
        current_len = len(waveform)

        if current_len < self.target_samples:
            pad_width = self.target_samples - current_len
            return np.pad(waveform, (0, pad_width), mode="constant")

        if current_len > self.target_samples:
            start = (current_len - self.target_samples) // 2
            return waveform[start : start + self.target_samples]

        return waveform

    def extract_features(self, file_path: Path) -> np.ndarray:
        """Convert a single WAV file into an 80-element (mean + std MFCC) vector."""
        # Resample to 16 kHz and mix down to mono
        waveform, _ = librosa.load(file_path, sr=self.target_sr, mono=True)

        # Strip leading and trailing silence
        trimmed, _ = librosa.effects.trim(waveform, top_db=self.top_db)

        # Enforce uniform 5.0-second length (80,000 samples)
        fixed_wave = self._pad_or_crop(trimmed)

        # Compute 2D MFCC matrix of shape (n_mfcc, time_frames)
        mfccs = librosa.feature.mfcc(
            y=fixed_wave,
            sr=self.target_sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )

        # Aggregate across time into a 1D vector of shape (2 * n_mfcc,) -> (80,)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        return np.concatenate([mfcc_mean, mfcc_std]).astype(np.float32)

    def process_directory(
        self, input_dir: Path, output_dir: Path
    ) -> tuple[np.ndarray, list[str]]:
        """Validate all WAV files in input_dir and save stacked MFCC matrix to output_dir."""
        inspector = AudioInspector(target_sr=self.target_sr)
        valid_records = inspector.inspect_directory(input_dir)

        feature_rows: list[np.ndarray] = []
        processed_files: list[str] = []

        for record in valid_records:
            wav_path = input_dir / record["file"]
            features = self.extract_features(wav_path)
            feature_rows.append(features)
            processed_files.append(record["file"])
            logger.info("EXTRACTED | %s | shape=%s", record["file"], features.shape)

        if not feature_rows:
            logger.warning("No valid audio files found to extract in %s", input_dir)
            return np.empty((0, self.n_mfcc * 2), dtype=np.float32), []

        feature_matrix = np.vstack(feature_rows)

        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "X_features.npy"
        np.save(out_path, feature_matrix)
        logger.info("Saved feature matrix %s to %s", feature_matrix.shape, out_path)

        manifest_path = output_dir / "labels.csv"
        if manifest_path.exists():
            import csv

            with manifest_path.open(mode="r", encoding="utf-8") as f:
                by_name = {row["filename"]: row for row in csv.DictReader(f)}
            aligned = [by_name[name] for name in processed_files if name in by_name]
            with manifest_path.open(mode="w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["filename", "label", "subject_id"])
                writer.writeheader()
                writer.writerows(aligned)
            logger.info("Aligned %d manifest rows in %s", len(aligned), manifest_path)

        return feature_matrix, processed_files


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Extract 40-band MFCC features from WAV files.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=SAMPLE_DATA_DIR,
        help="Directory containing input .wav files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory to save extracted .npy feature matrix",
    )
    args = parser.parse_args()

    preprocessor = AudioPreprocessor()
    preprocessor.process_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()