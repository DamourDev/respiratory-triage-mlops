from pathlib import Path

# Resolve repository root dynamically so paths work across WSL, Colab, and Docker
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR: Path = PROJECT_ROOT / "data" / "sample_local"

# Clinical and technical audio validation thresholds
TARGET_SAMPLE_RATE: int = 16000
MIN_DURATION_SEC: float = 0.5
MAX_DURATION_SEC: float = 120.0
MIN_RMS_ENERGY: float = 1e-4

# Output directory for extracted feature matrices (git-ignored)
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"

# Spectral preprocessing and 40-band MFCC feature extraction constants
FIXED_DURATION_SEC: float = 5.0
N_MFCC: int = 40
N_FFT: int = 2048
HOP_LENGTH: int = 512
TOP_DB_TRIM: int = 30

# Output directory for serialized model artifacts (git-ignored)
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Reproducible cross-validation and model training settings
RANDOM_SEED: int = 42
N_SPLITS: int = 5