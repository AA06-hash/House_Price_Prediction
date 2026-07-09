<div align="center">

# 🏠 House Price Prediction

<p align="center">
  <img src="images/project_banner.png" width="900" alt="House Price Prediction Banner">
</p>

**A modular Machine Learning project that predicts house prices from structural and location-based features using Linear Regression.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)

</div>

---

## ⭐ Key Highlights

- Built using Python and Scikit-learn
- Linear Regression model for house price prediction
- Automated data preprocessing (cleaning + encoding)
- Seven visualization plots (EDA + model diagnostics)
- Model persistence using Joblib
- Modular project structure

---

## 📌 Overview

This project builds an end-to-end **Linear Regression** pipeline that predicts house prices based on features like area, number of bedrooms/bathrooms, stories, parking, and amenities (air conditioning, hot water heating, etc.).

It covers the full ML lifecycle: data loading → exploratory data analysis → cleaning → encoding → training → evaluation → prediction → model persistence — organized into clean, reusable Python modules rather than a single script.

---

## ✨ Features

- ✅ Modular Python project structure (`src/` package, no notebook required to run it)
- ✅ Automated data cleaning (duplicate removal, missing-value handling)
- ✅ Categorical encoding (Yes/No → 1/0, one-hot encoding for `furnishingstatus`)
- ✅ 7 auto-generated visualizations for EDA + model diagnostics
- ✅ Standard regression metrics: MAE, MSE, RMSE, R²
- ✅ Model persistence with `joblib` (reload and predict without retraining)
- ✅ Simple prediction API for new, unseen houses
- ✅ One command (`python main.py`) runs the entire pipeline end-to-end

---

## 🛠️ Tech Stack

| Category            | Tools                          |
|---------------------|---------------------------------|
| Language             | Python 3.x                     |
| Data Handling        | Pandas, NumPy                  |
| Visualization        | Matplotlib, Seaborn            |
| Machine Learning      | Scikit-learn (Linear Regression) |
| Model Persistence    | Joblib                         |

---

## 📁 Project Structure

```
House_Price_Prediction/
│
├── dataset/
│   └── Housing.csv                 # Source dataset
│
├── models/
│   └── linear_regression.pkl       # Trained model (saved via joblib)
│
├── images/                         # Auto-generated plots
│   ├── price_distribution.png
│   ├── area_vs_price.png
│   ├── correlation_heatmap.png
│   ├── boxplot_outliers.png
│   ├── actual_vs_predicted.png
│   ├── residual_errors.png
│   └── feature_coefficients.png
│
├── src/
│   ├── utils.py                    # Shared paths & constants
│   ├── data_preprocessing.py       # Load, clean, encode, split
│   ├── visualization.py            # EDA + model diagnostic plots
│   ├── train_model.py              # Train & save the model
│   ├── evaluate_model.py           # MAE / MSE / RMSE / R²
│   └── predict.py                  # Load model & predict new prices
│
├── main.py                         # Runs the full pipeline end-to-end
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

This project uses the **Housing Price Prediction** dataset available on Kaggle:

🔗 [https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction)

It contains 545 rows and 13 columns:

| Feature            | Description                          |
|---------------------|----------------------------------------|
| `price`             | Target variable — house price          |
| `area`              | House area (sq. ft.)                   |
| `bedrooms`          | Number of bedrooms                     |
| `bathrooms`         | Number of bathrooms                    |
| `stories`           | Number of floors                       |
| `mainroad`          | Located on main road (Yes/No)          |
| `guestroom`         | Has a guest room (Yes/No)              |
| `basement`          | Has a basement (Yes/No)                |
| `hotwaterheating`   | Has hot water heating (Yes/No)         |
| `airconditioning`   | Has air conditioning (Yes/No)          |
| `parking`           | Number of parking spaces               |
| `prefarea`          | In a preferred area (Yes/No)           |
| `furnishingstatus`  | Furnished / Semi-furnished / Unfurnished |

> Place the dataset at `dataset/Housing.csv`. Any CSV with these exact column names will work out of the box.

---

## 🔄 Workflow

```
Load Dataset
     │
     ▼
Data Exploration  (shape, dtypes, summary stats, missing values)
     │
     ▼
Data Cleaning     (remove duplicates, handle missing values)
     │
     ▼
Encoding          (Yes/No → 1/0, one-hot encode furnishingstatus)
     │
     ▼
Train-Test Split  (80/20, random_state=42)
     │
     ▼
Train Linear Regression   →  y = mX + c
     │
     ▼
Evaluate Performance   (MAE, MSE, RMSE, R²)
     │
     ▼
Predict House Price
     │
     ▼
Save Model  →  models/linear_regression.pkl
```

---

## 📈 Results

Evaluated on a held-out 20% test set:

| Metric        | Value              |
|----------------|--------------------|
| **MAE**        | ₹970,043.40        |
| **MSE**        | 1.75 × 10¹²        |
| **RMSE**       | ₹1,324,506.96      |
| **R² Score**   | 0.6529             |

The Linear Regression model achieved an R² score of **0.6529**, indicating that it explains approximately **65% of the variation** in house prices on the test dataset.

---

## 🖼️ Visualizations

### Exploratory Data Analysis

<table>
<tr>
<td width="50%">

**Price Distribution**
![Price Distribution](images/price_distribution.png)

</td>
<td width="50%">

**Correlation Heatmap**
![Correlation Heatmap](images/correlation_heatmap.png)

</td>
</tr>
<tr>
<td width="50%">

**Area vs Price**
![Area vs Price](images/area_vs_price.png)

</td>
<td width="50%">

**Boxplot — Outlier Detection**
![Boxplot Outliers](images/boxplot_outliers.png)

</td>
</tr>
</table>

### Model Diagnostics

<table>
<tr>
<td width="50%">

**Actual vs Predicted Price**
![Actual vs Predicted](images/actual_vs_predicted.png)

*Shows how closely predictions track actual prices — points closer to the red dashed line indicate more accurate predictions.*

</td>
<td width="50%">

**Residual Error Plot**
![Residual Errors](images/residual_errors.png)

*Shows prediction errors (actual − predicted) across the price range. The widening spread at higher prices suggests the model struggles more with expensive houses.*

</td>
</tr>
</table>

**Feature Coefficients**
![Feature Coefficients](images/feature_coefficients.png)

*Shows which features push price up (blue) or down (red), and by how much. `bathrooms`, `airconditioning`, and `prefarea` are the strongest positive drivers in this dataset.*

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/AA06-hash/House_Price_Prediction.git
cd House_Price_Prediction

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the entire pipeline (preprocessing → EDA plots → training → evaluation → sample prediction → model saving) with a single command:

```bash
python main.py
```

This will:
1. Load and explore `dataset/Housing.csv`
2. Clean and encode the data
3. Generate 7 plots into `images/`
4. Train a Linear Regression model
5. Print MAE / MSE / RMSE / R² on the test set
6. Run a sample prediction
7. Save the trained model to `models/linear_regression.pkl`

**Sample console output:**

```
============================================================
Model Evaluation
============================================================
MAE       : 970,043.40
MSE       : 1,754,318,687,330.66
RMSE      : 1,324,506.96
R2 Score  : 0.6529

============================================================
Sample Prediction
============================================================
Input: {'area': 2500, 'bedrooms': 4, 'bathrooms': 3, 'stories': 2,
        'mainroad': 'yes', 'airconditioning': 'yes', 'parking': 2,
        'furnishingstatus': 'semi-furnished', ...}
Predicted House Price: 6,737,505

Model saved to: models/linear_regression.pkl
```

---

## 🔮 Sample Prediction

Use the saved model to predict the price of a new house:

```python
from src.predict import predict_price

house = {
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

price = predict_price(house)
print(f"Predicted House Price: ₹{price:,.0f}")
# Predicted House Price: ₹6,737,505
```

---

## 🚀 Future Enhancements

- [ ] Random Forest Regression
- [ ] Decision Tree Regression
- [ ] XGBoost
- [ ] Streamlit Web App
- [ ] Flask Deployment

---

## 👤 Author

**Avani Ashiha**

- GitHub: [https://github.com/AA06-hash](https://github.com/AA06-hash)
- LinkedIn: [Avani Ashiha](https://www.linkedin.com/in/avani-ashiha-s-15983a291/)

<div align="center">

If you found this project useful, consider giving it a ⭐!

</div>