import argparse
import csv
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, N_SPLITS, PROCESSED_DATA_DIR, RANDOM_SEED, SAMPLE_DATA_DIR

logger = logging.getLogger(__name__)


class ClassicalBaselineTrainer:
    """Trains and cross-validates a leak-free classical ML baseline on MFCC features."""

    def __init__(self, n_splits: int = N_SPLITS, random_seed: int = RANDOM_SEED) -> None:
        self.n_splits = n_splits
        self.random_seed = random_seed

    def _build_pipeline(self) -> Pipeline:
        """Create a leak-free scaler + balanced Random Forest pipeline."""
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=self.random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    @staticmethod
    def load_manifest(manifest_path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Read labels.csv (filename, label, subject_id) without extra dependencies."""
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        labels: list[int] = []
        groups: list[str] = []

        with manifest_path.open(mode="r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                labels.append(int(row["label"]))
                groups.append(row["subject_id"].strip())

        return np.array(labels, dtype=np.int64), np.array(groups)

    def train_and_evaluate(
        self, features_path: Path, manifest_path: Path, models_dir: Path
    ) -> dict:
        """Run StratifiedGroupKFold CV, log clinical metrics, and save final model."""
        if not features_path.is_file():
            raise FileNotFoundError(f"Feature matrix not found: {features_path}")

        X = np.load(features_path)
        y, groups = self.load_manifest(manifest_path)

        if len(X) != len(y):
            raise ValueError(f"Row mismatch: X has {len(X)} rows, manifest has {len(y)} rows.")

        unique_groups = len(np.unique(groups))
        min_groups_per_class = min(
            len(np.unique(groups[y == cls])) for cls in np.unique(y)
        )
        effective_splits = min(self.n_splits, min_groups_per_class)
        if effective_splits < 2:
            raise ValueError("Need at least 2 distinct subject_id groups per class for group splitting.")
        sgkf = StratifiedGroupKFold(n_splits=effective_splits)
        oof_probs = np.zeros(len(y), dtype=np.float64)
        oof_preds = np.zeros(len(y), dtype=np.int64)

        for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1):
            pipe = self._build_pipeline()
            pipe.fit(X[train_idx], y[train_idx])

            probs = pipe.predict_proba(X[val_idx])[:, 1]
            preds = (probs >= 0.5).astype(np.int64)

            oof_probs[val_idx] = probs
            oof_preds[val_idx] = preds
            logger.info(
                "Fold %d/%d | val_samples=%d | val_subjects=%d",
                fold,
                effective_splits,
                len(val_idx),
                len(np.unique(groups[val_idx])),
            )

        metrics = {
            "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
            "sensitivity_recall": round(float(recall_score(y, oof_preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y, oof_preds, zero_division=0)), 4),
            "n_samples": int(len(y)),
            "n_subjects": int(unique_groups),
        }
        logger.info("OOF Metrics | %s", metrics)

        # Fit final baseline model on full dataset and export artifacts
        final_model = self._build_pipeline()
        final_model.fit(X, y)

        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "baseline_rf.joblib"
        metrics_path = models_dir / "baseline_metrics.json"

        joblib.dump(final_model, model_path)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        logger.info("Saved baseline model to %s", model_path)

        return metrics


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Train leak-free classical MFCC baseline.")
    parser.add_argument(
        "--features",
        type=Path,
        default=PROCESSED_DATA_DIR / "X_features.npy",
        help="Path to extracted X_features.npy",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=SAMPLE_DATA_DIR / "labels.csv",
        help="Path to CSV manifest with filename,label,subject_id",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory to save trained model and metrics",
    )
    args = parser.parse_args()

    trainer = ClassicalBaselineTrainer()
    trainer.train_and_evaluate(args.features, args.manifest, args.models_dir)


if __name__ == "__main__":
    main()