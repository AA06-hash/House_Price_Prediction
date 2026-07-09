"""
evaluate_model.py
------------------
Evaluates a trained model's performance on the test set using:
    - Mean Absolute Error (MAE)
    - Mean Squared Error (MSE)
    - Root Mean Squared Error (RMSE)
    - R2 Score
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils import print_section
from train_model import run_training
from visualization import generate_model_diagnostic_plots


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute standard regression metrics on the test set."""
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def print_metrics(metrics: dict) -> None:
    print_section("Model Evaluation")
    print(f"MAE       : {metrics['MAE']:,.2f}")
    print(f"MSE       : {metrics['MSE']:,.2f}")
    print(f"RMSE      : {metrics['RMSE']:,.2f}")
    print(f"R2 Score  : {metrics['R2']:.4f}")


def run_evaluation(verbose: bool = True, make_plots: bool = True):
    """Train (if needed) and evaluate the model end-to-end."""
    model, X_train, X_test, y_train, y_test = run_training(verbose=verbose)
    metrics = evaluate_model(model, X_test, y_test)

    if verbose:
        print_metrics(metrics)

    if make_plots:
        y_pred = model.predict(X_test)
        generate_model_diagnostic_plots(model, list(X_train.columns), y_test, y_pred)

    return metrics


if __name__ == "__main__":
    run_evaluation()