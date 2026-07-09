"""
data_preprocessing.py
----------------------
Handles loading the raw housing data and turning it into clean,
model-ready features:
    1. Load the CSV
    2. Explore (basic info)
    3. Clean (duplicates, missing values)
    4. Encode Yes/No columns as 1/0
    5. One-hot encode `furnishingstatus`
    6. Split into train/test sets
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import (
    DATASET_PATH,
    BINARY_COLUMNS,
    CATEGORICAL_COLUMN,
    TARGET_COLUMN,
    print_section,
)


def load_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """Read the housing dataset from disk."""
    df = pd.read_csv(path)
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print a quick summary of the dataset (shape, dtypes, stats, NaNs)."""
    print_section("Data Preview")
    print(df.head())

    print_section("Shape")
    print(df.shape)

    print_section("Column Names")
    print(list(df.columns))

    print_section("Data Types")
    print(df.dtypes)

    print_section("Statistical Summary")
    print(df.describe())

    print_section("Missing Values")
    print(df.isnull().sum())


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows and handle missing values."""
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed:
        print(f"Removed {removed} duplicate row(s).")

    # Numeric columns: fill missing values with the median
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Categorical/object columns: fill missing values with the mode
    object_cols = df.select_dtypes(include="object").columns
    for col in object_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_data(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Yes/No columns to 1/0 and one-hot encode furnishingstatus."""
    df = df.copy()

    for col in BINARY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0})

    if CATEGORICAL_COLUMN in df.columns:
        df = pd.get_dummies(df, columns=[CATEGORICAL_COLUMN], drop_first=True)
        # Convert any resulting bool columns to int for consistency
        dummy_cols = [c for c in df.columns if c.startswith(f"{CATEGORICAL_COLUMN}_")]
        df[dummy_cols] = df[dummy_cols].astype(int)

    return df


def split_features_target(df: pd.DataFrame):
    """Separate the dataframe into features (X) and target (y)."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def train_test_split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Standard 80/20 train-test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def preprocess(path: str = DATASET_PATH, verbose: bool = True):
    """
    Full preprocessing pipeline. Returns X_train, X_test, y_train, y_test.
    """
    df = load_data(path)

    if verbose:
        explore_data(df)

    df = clean_data(df)
    df = encode_data(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    if verbose:
        print_section("Preprocessing Complete")
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Testing samples : {X_test.shape[0]}")
        print(f"Feature columns : {list(X.columns)}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    preprocess()
