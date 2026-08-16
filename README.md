# California Housing Price Predictor

Predicts home sale prices in California using property features (bedrooms, bathrooms, lot size, square footage) combined with real, current market data from Zillow's Home Value Index (ZHVI) at the zip-code level.

## Problem

Home prices in California vary enormously by neighborhood, and raw listing datasets rarely capture *why* — a house's price depends not just on its size and features, but on the market conditions of its specific zip code. This project engineers a location-price feature from real Zillow market data and combines it with individual listing features to build a more grounded prediction model than property features alone.

## Data Sources

- **[USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset)** (Kaggle) — 2.2M+ individual property listings across the US, filtered to California
- **[Zillow Research Data](https://www.zillow.com/research/data/)** — ZHVI (Zillow Home Value Index), zip-code level, used as a real-time market price signal

## Approach

1. **Data cleaning** — filtered ~2.2M raw listings down to ~66K valid California, for-sale listings, removing data entry errors (e.g. impossible bed/bath counts, a price integer-overflow bug, unrealistic square footage)
2. **Feature engineering** — merged in Zillow's zip-code-level current market price as a location signal, in place of one-hot encoding hundreds of sparse city/zip categories
3. **EDA** — confirmed right-skewed price distribution and applied a log transform; visually validated `house_size` and location price as predictive features
4. **Modeling** — trained a baseline Linear Regression model, diagnosed an outlier-extrapolation issue caused by the log transform, then trained a Random Forest Regressor which resolved it

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression (baseline) | $4,958,319 | $455,381 | 0.67 |
| Random Forest Regressor (final) | $497,666 | $223,932 | 0.78 |

The Random Forest model was selected as the final model — it produces far more consistent errors (no runaway outlier predictions) and explains ~78% of price variance on held-out test data.

## Key Technical Challenges

- **Data quality bugs**: caught and fixed a 32-bit integer overflow in the price column, a zip-code formatting mismatch that silently broke an early merge (0.4% → 47% missing values before the fix), and a column mix-up (Zillow's internal `RegionID` vs. the actual `RegionName` zip code) that was corrupting the location-price join
- **Skewed target handling**: diagnosed why RMSE and MAE disagreed sharply for the linear model (a single extreme log-scale prediction exploding into a nonsensical dollar value after inverse-transform) and resolved it by switching to a tree-based model

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter Notebook

## Example Usage

```python
import joblib
import pandas as pd

model = joblib.load('house_price_model.pkl')

example_house = pd.DataFrame({
    'bed': [3],
    'bath': [2],
    'acre_lot': [0.2],
    'house_size': [1800],
    'current_price': [750000]  # Zillow zip-level estimate for the location
})

predicted_price = model.predict(example_house)
print(f"Predicted price: ${predicted_price[0]:,.2f}")
```
