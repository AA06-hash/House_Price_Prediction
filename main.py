"""
main.py
-------
Entry point that runs the full House Price Prediction workflow:

    Load Dataset -> Explore -> Clean -> Encode -> Split ->
    Train -> Evaluate -> Predict -> Save Model

Usage:
    python main.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from utils import print_section  # noqa: E402
from data_preprocessing import preprocess  # noqa: E402
from visualization import generate_all_plots, generate_model_diagnostic_plots  # noqa: E402
from train_model import train_model, save_model  # noqa: E402
from evaluate_model import evaluate_model, print_metrics  # noqa: E402
from predict import predict_price  # noqa: E402


def main():
    # 1-6: Load, explore, clean, encode, split
    X_train, X_test, y_train, y_test = preprocess(verbose=True)

    # EDA plots (uses the raw dataset internally)
    generate_all_plots()

    # 7: Train
    print_section("Training Linear Regression Model")
    model = train_model(X_train, y_train)

    # 8: Evaluate
    metrics = evaluate_model(model, X_test, y_test)
    print_metrics(metrics)

    # Model diagnostic plots: actual vs predicted, residuals, coefficients
    y_pred = model.predict(X_test)
    generate_model_diagnostic_plots(model, list(X_train.columns), y_test, y_pred)

    # 9: Predict a sample house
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
    price = predict_price(sample_house, model=model, feature_columns=list(X_train.columns))
    print(f"Input: {sample_house}")
    print(f"Predicted House Price: {price:,.0f}")

    # 10: Save model
    save_model(model, feature_columns=list(X_train.columns))

    print_section("Workflow Complete")


if __name__ == "__main__":
    main()