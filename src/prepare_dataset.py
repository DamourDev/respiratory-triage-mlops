import argparse
import csv
import logging
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src.config import PROCESSED_DATA_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

# Ordered open-access mirrors for ICBHI 2017 Respiratory Sound Database (~1.47 GB)
ICBHI_MIRROR_URLS = [
    "https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip",
    "https://huggingface.co/datasets/lewtun/icbhi2017/resolve/main/ICBHI_final_database.zip",
]


class ICBHIPreparer:
    """Downloads ICBHI 2017 directly to ephemeral storage and builds labels.csv."""

    def __init__(self, raw_dir: Path, manifest_out: Path) -> None:
        self.raw_dir = raw_dir
        self.manifest_out = manifest_out

    @staticmethod
    def _stream_with_headers(url: str, dest: Path) -> None:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    def download_and_extract(self, urls: list[str] = ICBHI_MIRROR_URLS) -> Path:
        """Stream public archive to raw_dir using browser headers + mirror fallbacks."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.raw_dir / "ICBHI_final_database.zip"

        if not zip_path.exists():
            last_err: Exception | None = None
            for url in urls:
                try:
                    logger.info("Downloading ICBHI 2017 dataset from %s ...", url)
                    self._stream_with_headers(url, zip_path)
                    logger.info("Download complete: %s", zip_path)
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as err:
                    logger.warning("Mirror failed (%s): %s", url, err)
                    zip_path.unlink(missing_ok=True)
                    last_err = err
            else:
                raise RuntimeError(f"All ICBHI mirrors failed. Last error: {last_err}")
        else:
            logger.info("Archive already present at %s, skipping download.", zip_path)

        audio_dir = self.raw_dir / "extracted"
        if not audio_dir.exists():
            logger.info("Extracting archive into %s ...", audio_dir)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(audio_dir)

        return audio_dir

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
        """Flatten WAV files into a clean audio folder and write aligned labels.csv."""
        diagnosis_file = self._find_diagnosis_file(search_root)
        diagnosis_map = self._load_diagnosis_map(diagnosis_file)
        logger.info("Loaded diagnoses for %d patients from %s", len(diagnosis_map), diagnosis_file.name)

        clean_audio_dir = self.raw_dir / "wav_files"
        clean_audio_dir.mkdir(parents=True, exist_ok=True)

        wav_files = sorted(search_root.rglob("*.wav"), key=lambda p: p.name)
        rows: list[tuple[str, int, str]] = []

        for wav_path in wav_files:
            # Skip already-copied files if re-running
            if wav_path.parent == clean_audio_dir:
                continue
            subject_id = wav_path.name.split("_")[0]
            if subject_id not in diagnosis_map:
                logger.warning("Skipping %s: unknown subject_id '%s'", wav_path.name, subject_id)
                continue

            target_wav = clean_audio_dir / wav_path.name
            if not target_wav.exists():
                wav_path.replace(target_wav)

            rows.append((wav_path.name, diagnosis_map[subject_id], subject_id))

        # Sort rows strictly by filename to match AudioInspector.inspect_directory order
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