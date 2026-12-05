import argparse
import csv
import logging
import shutil
from pathlib import Path

import kagglehub

from src.config import PROCESSED_DATA_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

KAGGLE_ICBHI_DATASET = "vbookshelf/respiratory-sound-database"


class ICBHIPreparer:
    """Fetches ICBHI 2017 via KaggleHub and builds standardized labels.csv."""

    def __init__(self, raw_dir: Path, manifest_out: Path) -> None:
        self.raw_dir = raw_dir
        self.manifest_out = manifest_out

    def download_and_extract(self, dataset_slug: str = KAGGLE_ICBHI_DATASET) -> Path:
        """Download ICBHI 2017 dataset via KaggleHub CDN and return local root path."""
        logger.info("Fetching ICBHI 2017 dataset (%s) via KaggleHub ...", dataset_slug)
        dataset_path = Path(kagglehub.dataset_download(dataset_slug))
        logger.info("Dataset available at: %s", dataset_path)
        return dataset_path

    @staticmethod
    def _find_diagnosis_file(search_root: Path) -> Path:
        """Locate the patient diagnosis lookup table inside extracted folders."""
        for candidate in search_root.rglob("*diagnosis*.txt"):
            return candidate
        for candidate in search_root.rglob("*diagnosis*.csv"):
            return candidate
        raise FileNotFoundError(f"Could not find patient diagnosis file under {search_root}")

    @staticmethod
    def _load_diagnosis_map(diagnosis_file: Path) -> dict[str, int]:
        """Map patient_id ('101'..'226') -> binary label (0=Healthy, 1=Abnormal)."""
        diagnosis_map: dict[str, int] = {}
        with diagnosis_file.open(mode="r", encoding="utf-8") as f:
            for line in f:
                clean = line.strip()
                if not clean:
                    continue
                parts = clean.replace(",", "\t").split("\t")
                if len(parts) < 2:
                    continue
                patient_id, condition = parts[0].strip(), parts[1].strip().lower()
                if not patient_id.isdigit():
                    continue
                diagnosis_map[patient_id] = 0 if condition == "healthy" else 1
        return diagnosis_map

    def build_manifest(self, search_root: Path) -> Path:
        """Copy WAV files into a clean audio folder and write aligned labels.csv."""
        diagnosis_file = self._find_diagnosis_file(search_root)
        diagnosis_map = self._load_diagnosis_map(diagnosis_file)
        logger.info("Loaded diagnoses for %d patients from %s", len(diagnosis_map), diagnosis_file.name)

        clean_audio_dir = self.raw_dir / "wav_files"
        clean_audio_dir.mkdir(parents=True, exist_ok=True)

        wav_files = sorted(search_root.rglob("*.wav"), key=lambda p: p.name)
        rows: list[tuple[str, int, str]] = []
        seen_names: set[str] = set()

        for wav_path in wav_files:
            if wav_path.name in seen_names:
                continue
            seen_names.add(wav_path.name)

            subject_id = wav_path.name.split("_")[0]
            if subject_id not in diagnosis_map:
                logger.warning("Skipping %s: unknown subject_id '%s'", wav_path.name, subject_id)
                continue

            target_wav = clean_audio_dir / wav_path.name
            if not target_wav.exists():
                shutil.copy2(wav_path, target_wav)

            rows.append((wav_path.name, diagnosis_map[subject_id], subject_id))

        rows.sort(key=lambda r: r[0])

        self.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_out.open(mode="w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "label", "subject_id"])
            writer.writerows(rows)

        logger.info("Wrote %d records to manifest %s", len(rows), self.manifest_out)
        return clean_audio_dir


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Fetch and prepare ICBHI 2017 dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_icbhi",
        help="Temporary directory for downloaded archive and WAV files",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=PROCESSED_DATA_DIR / "labels.csv",
        help="Output path for standardized labels.csv",
    )
    args = parser.parse_args()

    preparer = ICBHIPreparer(raw_dir=args.raw_dir, manifest_out=args.manifest_out)
    extracted_dir = preparer.download_and_extract()
    clean_wav_dir = preparer.build_manifest(extracted_dir)
    logger.info("Ready for preprocessing! Run: python3 -m src.preprocess --input-dir %s", clean_wav_dir)


if __name__ == "__main__":
    main()
