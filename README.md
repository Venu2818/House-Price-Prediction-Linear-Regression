# House Price Prediction Using Linear Regression

## Project Overview
This project uses Machine Learning to predict house prices based on the area of a house in square feet using Simple Linear Regression.

It is a beginner-friendly Machine Learning project developed using Python.

## Objectives
- Understand the concept of Simple Linear Regression.
- Build a Machine Learning model using Python.
- Predict house prices based on house area.
- Evaluate model performance using different metrics.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure
```text
House-Price-Prediction-Linear-Regression/
│
├── data/
│   └── housing.csv
│
├── src/
│   └── train_model.py
│
├── outputs/
│   └── regression_plot.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Algorithm
Simple Linear Regression

The model uses house area as the independent variable and house price as the dependent variable.

## Model Evaluation
The model is evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared Score (R²)

## Sample Results
- Intercept: 7.0000
- Coefficient: 0.0400
- MAE: 0.2500 lakh
- RMSE: 0.5000 lakh
- R-squared: 0.9998

**Note:** The dataset contains illustrative synthetic data created for learning purposes. These results do not represent actual real-estate market accuracy.

## How to Run the Project

1. Clone the repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the Python script:

```bash
python src/train_model.py
```

4. Enter the house area in square feet to get the estimated price.

## Conclusion
This project demonstrates how Simple Linear Regression can be used to understand relationships between house area and price and make basic predictions using Machine Learning.


## Model Visualization

The following graph shows the relationship between house area and predicted house price.

![Linear Regression Graph](outputs/regression_plot.png)
