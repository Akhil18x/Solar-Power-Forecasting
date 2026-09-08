"""
Full-Year Solar Power Forecasting Pipeline
============================================
Trains on Jan-Sep 2025, validates on a held-out Oct-Dec 2025 season
(data the model never sees during training) — a realistic test of
how well the model generalizes to future, unseen periods.

Compares two models:
  1. Linear Regression  (matches the Excel LINEST model)
  2. Random Forest      (captures non-linear/seasonal effects)

Requirements: pandas, numpy, scikit-learn, openpyxl
    pip install pandas numpy scikit-learn openpyxl
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
INPUT_FILE = "indian_solar_weather_data_2025.xlsx"

df = pd.read_excel(INPUT_FILE)
df.columns = ["Timestamp", "Irradiance", "Temperature", "Humidity",
              "WindSpeed", "CloudCover", "Power"]

FEATURES = ["Irradiance", "Temperature", "Humidity", "WindSpeed", "CloudCover"]

# ---------------------------------------------------------------
# 2. Season-based train/test split
#    Train: Jan-Sep (9 months) | Test: Oct-Dec (held out, unseen)
# ---------------------------------------------------------------
df["month"] = df["Timestamp"].dt.month
train = df[df["month"] <= 9]
test = df[df["month"] > 9]

X_train, y_train = train[FEATURES], train["Power"]
X_test, y_test = test[FEATURES], test["Power"]

print(f"Train set: {len(train)} hours (Jan-Sep)")
print(f"Test set:  {len(test)} hours (Oct-Dec, held out)\n")


def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s}  MAE={mae:.4f} kW  RMSE={rmse:.4f} kW  R2={r2:.4f}")
    return mae, rmse, r2


# ---------------------------------------------------------------
# 3. Model 1: Linear Regression
# ---------------------------------------------------------------
lr = LinearRegression().fit(X_train, y_train)
pred_lr = np.clip(lr.predict(X_test), 0, None)

print("Model comparison (held-out Oct-Dec test set):")
evaluate("Linear Regression", y_test, pred_lr)

print("\nLinear model coefficients:")
for f, c in zip(FEATURES, lr.coef_):
    print(f"  {f:15s}: {c:+.6f}")
print(f"  {'Intercept':15s}: {lr.intercept_:+.6f}")

# ---------------------------------------------------------------
# 4. Model 2: Random Forest (captures non-linear/seasonal effects)
# ---------------------------------------------------------------
rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
pred_rf = np.clip(rf.predict(X_test), 0, None)
evaluate("Random Forest", y_test, pred_rf)

print("\nRandom Forest feature importances:")
for f, imp in sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:15s}: {imp:.4f}")

# ---------------------------------------------------------------
# 5. Pick best model and forecast an example day
# ---------------------------------------------------------------
best_model, best_name = (rf, "Random Forest") if r2_score(y_test, pred_rf) > r2_score(y_test, pred_lr) else (lr, "Linear Regression")
print(f"\nBest model on held-out test set: {best_name}")


def forecast_day(weather_df, model=best_model):
    """weather_df must have columns: Irradiance, Temperature, Humidity, WindSpeed, CloudCover"""
    preds = np.clip(model.predict(weather_df[FEATURES]), 0, None)
    return preds


# Demo: forecast the first day of the held-out test period (Oct 1) and compare to actual
demo_day = test.iloc[:24].reset_index(drop=True)
demo_pred = forecast_day(demo_day)
demo_day["Predicted Power (kW)"] = demo_pred.round(3)
demo_day["Hour"] = demo_day["Timestamp"].dt.strftime("%-I %p")

print(f"\nExample forecast — Oct 1, 2025 (unseen by model during training):")
print(demo_day[["Hour", "Irradiance", "Power", "Predicted Power (kW)"]]
      .rename(columns={"Power": "Actual Power (kW)"}).to_string(index=False))

# ---------------------------------------------------------------
# 6. Save results
# ---------------------------------------------------------------
demo_day.to_excel("oct1_forecast_demo.xlsx", index=False)
print("\nSaved demo forecast to oct1_forecast_demo.xlsx")
print("\nTo forecast any future day: build a DataFrame with columns")
print(f"{FEATURES} and call forecast_day(your_weather_df)")
