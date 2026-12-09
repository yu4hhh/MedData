"""Project-wide configuration for the Pediatric EBV Dynamic Risk Prediction data pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
INTERMEDIATE_DIR = OUTPUTS_DIR / "intermediate"
FINAL_DIR = OUTPUTS_DIR / "final"
FIGURES_DIR = OUTPUTS_DIR / "figures_tables"
DOCS_DIR = PROJECT_ROOT / "docs"

# Global random seed for reproducibility (audit sampling, SVD, splits)
RANDOM_SEED = 42

# Default Landmark days d (end-of-day prediction for horizon [d+1, d+7])
# At d=0..5, at-risk stays range from 5,000 -> 2,416 and 7-day sepsis events range from 98 -> 12.
DEFAULT_LANDMARK_DAYS = [0, 1, 2, 3, 4, 5]

# Prediction horizon length in days (Dataset_Description.pdf: [d+1, d+7])
PREDICTION_HORIZON_DAYS = 7

# Allowed feature prefix contract shared between Track A and Track B
ALLOWED_PREFIXES = ("base_", "y_", "lab_", "obs_", "dx_", "us_", "emb_")
KEY_COLUMNS = ("stay_id", "landmark_day")
SPLIT_COLUMNS = ("split", "fold")


def ensure_output_dirs() -> None:
    """Create standard output directories if they do not exist."""
    for d in (INTERMEDIATE_DIR, FINAL_DIR, FIGURES_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
