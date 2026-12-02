# House Price Prediction using Linear Regression

**Student:** Venu Srinivas  
**Class:** SYDS  
**Roll No.:** 55032

## Objective
Build a beginner-friendly machine-learning model that estimates house price from floor area using simple linear regression.

## Dataset
`data/housing.csv` contains `area_sqft` and `price_lakh`. If the file is missing, the script creates a small **illustrative practice dataset**. It is not actual property-market data. For a stronger real-world submission, replace it with a verified housing dataset and cite its source.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train_model.py
```

Enter an area in square feet when prompted. The script prints evaluation metrics and saves a regression chart in `outputs/`.

## Features
- Data loading and basic missing-value handling
- Train/test split
- Simple linear regression with scikit-learn
- MAE, RMSE and R-squared evaluation
- Interactive prediction for a user-entered area
- Regression plot

## Important limitation
House prices depend on location, age, condition, amenities and market conditions. This one-feature teaching model is not suitable for financial or property decisions.
