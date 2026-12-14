"""Shared filesystem paths for the ovulation prediction package."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PROJECT_ROOT / "Python_model" / "outputDir"
SAVED_MODELS_DIR = PACKAGE_DIR / "saved_models"
FIGURES_DIR = PACKAGE_DIR / "figures"
