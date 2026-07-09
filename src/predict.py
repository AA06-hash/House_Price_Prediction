"""
predict.py
----------
Loads the saved Linear Regression model and predicts the price of a
new house given its features.
"""

import pandas as pd
import joblib

from utils import MODEL_PATH, BINARY_COLUMNS, CATEGORICAL_COLUMN, print_section


def load_model(path: str = MODEL_PATH):
    """Load the trained model + the feature column order it expects."""
    payload = joblib.load(path)
    return payload["model"], payload["feature_columns"]


def _prepare_input(raw: dict, feature_columns: list) -> pd.DataFrame:
    """
    Turn a raw, human-friendly feature dict (with 'Yes'/'No' strings and a
    'furnishingstatus' string) into the exact one-hot-encoded row the model
    was trained on.
    """
    df = pd.DataFrame([raw])

    # Normalize Yes/No -> 1/0
    for col in BINARY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})

    # One-hot encode furnishing status the same way training did
    if CATEGORICAL_COLUMN in df.columns:
        df = pd.get_dummies(df, columns=[CATEGORICAL_COLUMN])

    # Add any missing dummy/feature columns as 0, then reorder to match training
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    return df


def predict_price(features: dict, model=None, feature_columns=None) -> float:
    """
    Predict the price for a single house.

    `features` example:
        {
            "area": 2500,
            "bedrooms": 4,
            "bathrooms": 3,
            "stories": 2,
            "mainroad": "yes",
            "guestroom": "no",
            "basement": "no",
            "hotwaterheating": "no",
            "airconditioning": "yes",
            "parking": 2,
            "prefarea": "no",
            "furnishingstatus": "semi-furnished",
        }
    """
    if model is None or feature_columns is None:
        model, feature_columns = load_model()

    X_new = _prepare_input(features, feature_columns)
    prediction = model.predict(X_new)[0]
    return float(prediction)


if __name__ == "__main__":
    print_section("Sample Prediction")

    sample_house = {
        "area": 2500,
        "bedrooms": 4,
        "bathrooms": 3,
        "stories": 2,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "parking": 2,
        "prefarea": "no",
        "furnishingstatus": "semi-furnished",
    }

    price = predict_price(sample_house)
    print(f"Input features: {sample_house}")
    print(f"Predicted House Price: {price:,.0f}")
