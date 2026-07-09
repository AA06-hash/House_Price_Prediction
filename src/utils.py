"""
utils.py
--------
Shared constants and small helper functions used across the project.
"""

import os

# ---------------------------------------------------------------------------
# Project paths (resolved relative to this file so scripts work regardless
# of the current working directory they are launched from).
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)

DATASET_PATH = os.path.join(ROOT_DIR, "dataset", "Housing.csv")
MODEL_DIR = os.path.join(ROOT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "linear_regression.pkl")
IMAGES_DIR = os.path.join(ROOT_DIR, "images")

# Columns that hold simple Yes/No values -> converted to 1/0
BINARY_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

# Categorical column that needs one-hot encoding
CATEGORICAL_COLUMN = "furnishingstatus"

TARGET_COLUMN = "price"


def ensure_dir(path: str) -> None:
    """Create a directory if it doesn't already exist."""
    os.makedirs(path, exist_ok=True)


def print_section(title: str) -> None:
    """Pretty-print a section header to the console."""
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}")
