"""
visualization.py
-----------------
Generates the exploratory data analysis (EDA) plots for the housing
dataset and saves them to the images/ directory:
    - price_distribution.png
    - area_vs_price.png
    - correlation_heatmap.png
    - boxplot_outliers.png
"""

import os
import matplotlib
matplotlib.use("Agg")  # safe for headless / non-interactive environments
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from utils import IMAGES_DIR, DATASET_PATH, ensure_dir, print_section

sns.set_theme(style="whitegrid")


def plot_price_distribution(df: pd.DataFrame, out_dir: str = IMAGES_DIR) -> str:
    """Histogram of the price column."""
    ensure_dir(out_dir)
    plt.figure(figsize=(8, 5))
    sns.histplot(df["price"], kde=True, color="steelblue")
    plt.title("Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    path = os.path.join(out_dir, "price_distribution.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_area_vs_price(df: pd.DataFrame, out_dir: str = IMAGES_DIR) -> str:
    """Scatter plot of area vs price."""
    ensure_dir(out_dir)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="area", y="price", color="darkorange", alpha=0.7)
    plt.title("Area vs Price")
    plt.xlabel("Area")
    plt.ylabel("Price")
    path = os.path.join(out_dir, "area_vs_price.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: str = IMAGES_DIR) -> str:
    """Correlation heatmap across numeric columns."""
    ensure_dir(out_dir)
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    path = os.path.join(out_dir, "correlation_heatmap.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_boxplot_outliers(df: pd.DataFrame, out_dir: str = IMAGES_DIR) -> str:
    """Boxplot of price to visually inspect outliers."""
    ensure_dir(out_dir)
    plt.figure(figsize=(6, 6))
    sns.boxplot(y=df["price"], color="mediumseagreen")
    plt.title("Boxplot - Price Outliers")
    plt.ylabel("Price")
    path = os.path.join(out_dir, "boxplot_outliers.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_actual_vs_predicted(y_test, y_pred, out_dir: str = IMAGES_DIR) -> str:
    """Scatter plot comparing actual vs predicted prices, with a y=x reference line."""
    ensure_dir(out_dir)
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color="royalblue", edgecolor="k", linewidth=0.3)

    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="Perfect Prediction (y = x)")

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted Price")
    plt.legend()
    path = os.path.join(out_dir, "actual_vs_predicted.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_residual_errors(y_test, y_pred, out_dir: str = IMAGES_DIR) -> str:
    """Residual plot: prediction error (actual - predicted) vs predicted price."""
    ensure_dir(out_dir)
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    residuals = y_test - y_pred

    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.6, color="mediumseagreen", edgecolor="k", linewidth=0.3)
    plt.axhline(0, color="red", linestyle="--", linewidth=1.5)
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Error Plot")
    path = os.path.join(out_dir, "residual_errors.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_feature_coefficients(model, feature_names, out_dir: str = IMAGES_DIR) -> str:
    """Bar chart of the model's coefficients, sorted by magnitude of influence."""
    ensure_dir(out_dir)
    coefs = pd.Series(model.coef_, index=feature_names).sort_values()

    colors = ["indianred" if c < 0 else "steelblue" for c in coefs.values]

    plt.figure(figsize=(9, 6))
    plt.barh(coefs.index, coefs.values, color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Coefficient Value (impact on price)")
    plt.title("Feature Coefficients - Linear Regression")
    path = os.path.join(out_dir, "feature_coefficients.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def generate_model_diagnostic_plots(model, feature_names, y_test, y_pred, out_dir: str = IMAGES_DIR) -> None:
    """Generate the model-performance plots: actual vs predicted, residuals, coefficients."""
    print_section("Generating Model Diagnostic Plots")

    paths = [
        plot_actual_vs_predicted(y_test, y_pred, out_dir),
        plot_residual_errors(y_test, y_pred, out_dir),
        plot_feature_coefficients(model, feature_names, out_dir),
    ]

    for p in paths:
        print(f"Saved: {p}")


def generate_all_plots(df: pd.DataFrame = None, out_dir: str = IMAGES_DIR) -> None:
    """Generate and save every EDA plot."""
    if df is None:
        df = pd.read_csv(DATASET_PATH)

    print_section("Generating Visualizations")

    paths = [
        plot_price_distribution(df, out_dir),
        plot_area_vs_price(df, out_dir),
        plot_correlation_heatmap(df, out_dir),
        plot_boxplot_outliers(df, out_dir),
    ]

    for p in paths:
        print(f"Saved: {p}")


if __name__ == "__main__":
    generate_all_plots()