import argparse
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from src.config import (
    MAX_DURATION_SEC,
    MIN_DURATION_SEC,
    MIN_RMS_ENERGY,
    SAMPLE_DATA_DIR,
    TARGET_SAMPLE_RATE,
)

logger = logging.getLogger(__name__)


class AudioValidationError(Exception):
    """Raised when an audio file fails header, duration, or energy checks."""


class AudioInspector:
    """Validates WAV audio recordings against duration and signal energy rules."""

    def __init__(
        self,
        target_sr: int = TARGET_SAMPLE_RATE,
        min_duration: float = MIN_DURATION_SEC,
        max_duration: float = MAX_DURATION_SEC,
        min_rms: float = MIN_RMS_ENERGY,
    ) -> None:
        self.target_sr = target_sr
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_rms = min_rms

    def inspect_file(self, file_path: Path) -> dict:
        """Validate a single WAV file and return its acoustic metadata."""
        if not file_path.is_file() or file_path.suffix.lower() != ".wav":
            raise AudioValidationError(f"Invalid or non-WAV file: {file_path}")

        # Read WAV header first without loading the entire waveform into RAM
        try:
            info = sf.info(file_path)
        except sf.SoundFileError as exc:
            raise AudioValidationError(f"Corrupted audio header: {exc}") from exc

        # Enforce minimum and maximum clip duration bounds
        if not (self.min_duration <= info.duration <= self.max_duration):
            raise AudioValidationError(
                f"Duration {info.duration:.2f}s outside [{self.min_duration}s, {self.max_duration}s]"
            )

        # Load waveform to verify the recording is not pure silence
        data, _ = sf.read(file_path, dtype="float32")
        rms = float(np.sqrt(np.mean(data ** 2)))

        if rms < self.min_rms:
            raise AudioValidationError(f"Silent audio detected (RMS={rms:.6f})")

        return {
            "file": file_path.name,
            "samplerate": info.samplerate,
            "channels": info.channels,
            "duration_sec": round(info.duration, 3),
            "rms_energy": round(rms, 6),
            "valid": True,
        }

    def inspect_directory(self, dir_path: Path) -> list[dict]:
        """Scan all WAV files in a directory and collect metadata for valid clips."""
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        valid_records: list[dict] = []

        for wav_file in sorted(dir_path.glob("*.wav")):
            try:
                meta = self.inspect_file(wav_file)
                logger.info(
                    "PASS | %s | sr=%dHz | dur=%ss | rms=%s",
                    meta["file"],
                    meta["samplerate"],
                    meta["duration_sec"],
                    meta["rms_energy"],
                )
                valid_records.append(meta)
            except AudioValidationError as err:
                logger.warning("FAIL | %s | %s", wav_file.name, err)

        return valid_records


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Inspect and validate WAV cough recordings.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=SAMPLE_DATA_DIR,
        help="Directory containing .wav files to inspect",
    )
    args = parser.parse_args()

    inspector = AudioInspector()
    valid_files = inspector.inspect_directory(args.input_dir)
    logger.info("Summary: %d valid WAV file(s) passed inspection.", len(valid_files))


if __name__ == "__main__":
    main()