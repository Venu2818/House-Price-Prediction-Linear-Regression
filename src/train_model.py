"""
House Price Prediction using Simple Linear Regression
Student: Venu Srinivas | Class: SYDS | Roll No.: 55032

Run:
    pip install -r requirements.txt
    python src/train_model.py

The script creates a small illustrative dataset if data/housing.csv is absent.
For a real submission, replace it with a verified local housing dataset.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "housing.csv"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

def create_sample_data():
    # Illustrative practice data only; not actual market transaction data.
    rows = [
        (650, 32), (800, 39), (900, 43), (1000, 47), (1100, 51),
        (1200, 55), (1300, 59), (1400, 63), (1500, 67), (1600, 71),
        (1700, 75), (1800, 79), (1900, 83), (2000, 87), (2200, 95),
        (2400, 103), (2600, 111), (2800, 119), (3000, 127), (3200, 135)
    ]
    pd.DataFrame(rows, columns=["area_sqft", "price_lakh"]).to_csv(DATA, index=False)

def main():
    if not DATA.exists():
        create_sample_data()
        print("Created illustrative sample data at", DATA)

    df = pd.read_csv(DATA)
    required = {"area_sqft", "price_lakh"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    df = df.dropna(subset=["area_sqft", "price_lakh"])

    X = df[["area_sqft"]]
    y = df["price_lakh"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\\nHOUSE PRICE PREDICTION – LINEAR REGRESSION")
    print(f"Intercept: {model.intercept_:.4f}")
    print(f"Coefficient (per sq ft): {model.coef_[0]:.4f}")
    print(f"MAE: {mae:.4f} lakh")
    print(f"RMSE: {rmse:.4f} lakh")
    print(f"R-squared: {r2:.4f}")

    area = float(input("\\nEnter house area in square feet: "))
    predicted_price = model.predict(pd.DataFrame({"area_sqft": [area]}))[0]
    print(f"Estimated price: ₹{predicted_price:.2f} lakh")
    print("Note: This is a learning estimate, not a property valuation.")

    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, label="Observed data")
    line_x = pd.DataFrame({"area_sqft": sorted(X["area_sqft"])})
    plt.plot(line_x["area_sqft"], model.predict(line_x), label="Regression line")
    plt.xlabel("Area (square feet)")
    plt.ylabel("Price (₹ lakh)")
    plt.title("House Price Prediction using Linear Regression")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "regression_plot.png", dpi=150)
    print("\\nRegression plot saved to outputs/regression_plot.png")

if __name__ == "__main__":
    main()
