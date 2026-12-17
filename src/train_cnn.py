import argparse
import csv
import json
import logging
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from src.config import MODELS_DIR, N_SPLITS, PROCESSED_DATA_DIR, RANDOM_SEED

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_log_mel(
    wav_path: Path,
    target_sr: int = 16000,
    duration_sec: float = 5.0,
    n_mels: int = 64,
) -> np.ndarray:
    """Load audio, trim silence, pad/crop to 5.0s, and compute normalized 2D Log-Mel."""
    y, _ = librosa.load(wav_path, sr=target_sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)

    target_len = int(target_sr * duration_sec)
    if len(y) > target_len:
        start = (len(y) - target_len) // 2
        y = y[start : start + target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")

    mel = librosa.feature.melspectrogram(
        y=y, sr=target_sr, n_mels=n_mels, n_fft=1024, hop_length=256
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # Per-clip standardization for stable neural training
    std = log_mel.std() + 1e-6
    log_mel = (log_mel - log_mel.mean()) / std
    return log_mel.astype(np.float32)


class LungSpectrogramDataset(Dataset):
    """PyTorch Dataset serving (1, n_mels, time_frames) Log-Mel tensors."""

    def __init__(self, specs: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.specs = specs
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _spec_augment(self, x: np.ndarray) -> np.ndarray:
        """Light SpecAugment: random frequency and time masking."""
        x = x.copy()
        n_mels, n_frames = x.shape
        if np.random.rand() < 0.5:
            f = np.random.randint(1, 8)
            f0 = np.random.randint(0, max(1, n_mels - f))
            x[f0 : f0 + f, :] = 0.0
        if np.random.rand() < 0.5:
            t = np.random.randint(1, 25)
            t0 = np.random.randint(0, max(1, n_frames - t))
            x[:, t0 : t0 + t] = 0.0
        return x

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        spec = self.specs[idx]
        if self.augment:
            spec = self._spec_augment(spec)
        return (
            torch.from_numpy(spec).unsqueeze(0),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


class CompactLungCNN(nn.Module):
    """Lightweight 2D CNN with Global Average Pooling to avoid overfitting on 920 clips."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


def load_manifest(manifest_path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    filenames, labels, groups = [], [], []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            filenames.append(row["filename"].strip())
            labels.append(int(row["label"]))
            groups.append(row["subject_id"].strip())
    return filenames, np.array(labels, dtype=np.int64), np.array(groups)


def train_and_evaluate(
    audio_dir: Path,
    manifest_path: Path,
    models_dir: Path,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_SEED,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    filenames, y, groups = load_manifest(manifest_path)
    logger.info("Precomputing 64-band Log-Mel Spectrograms for %d files...", len(filenames))
    specs = np.stack([load_log_mel(audio_dir / fn) for fn in filenames], axis=0)
    logger.info("Spectrogram tensor shape: %s", specs.shape)

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    best_state = None
    best_global_auc = -1.0

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(specs, y, groups), start=1):
        train_ds = LungSpectrogramDataset(specs[train_idx], y[train_idx], augment=True)
        val_ds = LungSpectrogramDataset(specs[val_idx], y[val_idx], augment=False)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = CompactLungCNN().to(device)
        n_pos = max(1, int((y[train_idx] == 1).sum()))
        n_neg = max(1, int((y[train_idx] == 0).sum()))
        # Down-weight majority positive class (Abnormal=1) to penalize false alarms on Healthy=0
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        best_fold_auc = -1.0
        best_fold_probs = None
        best_fold_state = None

        for _ in range(1, epochs + 1):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            model.eval()
            val_probs_list = []
            with torch.no_grad():
                for xb, _ in val_loader:
                    logits = model(xb.to(device))
                    val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
            val_probs = np.concatenate(val_probs_list)
            fold_auc = float(roc_auc_score(y[val_idx], val_probs))
            if fold_auc > best_fold_auc:
                best_fold_auc = fold_auc
                best_fold_probs = val_probs
                best_fold_state = {k: v.cpu() for k, v in model.state_dict().items()}

        oof_probs[val_idx] = best_fold_probs
        logger.info("Fold %d/%d | best val ROC-AUC=%.4f", fold, n_splits, best_fold_auc)
        if best_fold_auc > best_global_auc:
            best_global_auc = best_fold_auc
            best_state = best_fold_state

    oof_preds = (oof_probs >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, oof_preds).ravel()

    metrics = {
        "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "sensitivity_recall": round(float(recall_score(y, oof_preds, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)), 4),
        "precision": round(float(precision_score(y, oof_preds, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, oof_preds)), 4),
        "n_samples": int(len(y)),
        "n_subjects": int(len(np.unique(groups))),
    }
    logger.info("OOF CNN Metrics (0.50 threshold) | %s", metrics)

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "cnn_mel.pt"
    metrics_path = models_dir / "cnn_metrics.json"
    torch.save(best_state, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved CNN checkpoint to %s", model_path)
    return metrics


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train 2D Log-Mel Spectrogram CNN.")
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DATA_DIR / "labels.csv")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    train_and_evaluate(args.audio_dir, args.manifest, args.models_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()