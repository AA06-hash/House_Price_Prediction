"""
train_model.py
---------------
Trains a Linear Regression model on the preprocessed housing data and
saves it to models/linear_regression.pkl using joblib.
"""

import joblib
from sklearn.linear_model import LinearRegression

from utils import MODEL_PATH, ensure_dir, MODEL_DIR, print_section
from data_preprocessing import preprocess


def train_model(X_train, y_train) -> LinearRegression:
    """Fit a Linear Regression model: y = mX + c."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def save_model(model, path: str = MODEL_PATH, feature_columns=None) -> None:
    """Persist the trained model (and feature column order) to disk."""
    ensure_dir(MODEL_DIR)
    payload = {"model": model, "feature_columns": feature_columns}
    joblib.dump(payload, path)
    print(f"Model saved to: {path}")


def run_training(verbose: bool = True):
    """End-to-end: preprocess data, train model, save it, return everything
    needed for evaluation."""
    X_train, X_test, y_train, y_test = preprocess(verbose=verbose)

    if verbose:
        print_section("Training Linear Regression Model")

    model = train_model(X_train, y_train)
    save_model(model, feature_columns=list(X_train.columns))

    if verbose:
        print("Model coefficients:")
        for col, coef in zip(X_train.columns, model.coef_):
            print(f"  {col}: {coef:,.2f}")
        print(f"Intercept: {model.intercept_:,.2f}")

    return model, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    run_training()
