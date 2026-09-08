"""
Solar Power Forecast - Linear Regression Model
================================================
Trains a linear regression model on one day of hourly solar data
(Irradiance, Temperature, Humidity -> Power) and forecasts the next
24 hours, assuming next-day weather repeats today's hourly pattern
(persistence assumption). Swap in real next-day weather forecasts
in `weather_forecast` below for a proper forecast.

Requirements: pandas, numpy, openpyxl
    pip install pandas numpy openpyxl
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------
# 1. Load training data
# ---------------------------------------------------------------
INPUT_FILE = "Book1.xlsx"   # path to your data file

df = pd.read_excel(INPUT_FILE, sheet_name="Sheet1")
df.columns = [
    "Timestamp", "Irradiance", "Temperature",
    "Humidity", "WindSpeed", "WindDirection", "Power"
]

# ---------------------------------------------------------------
# 2. Fit linear regression: Power = b0 + b1*Irradiance + b2*Temp + b3*Humidity
# ---------------------------------------------------------------
X = df[["Irradiance", "Temperature", "Humidity"]].to_numpy(dtype=float)
y = df["Power"].to_numpy(dtype=float)

# Add intercept column
X_design = np.column_stack([np.ones(len(X)), X])

# Ordinary least squares via normal equations (numpy lstsq is more stable)
coeffs, *_ = np.linalg.lstsq(X_design, y, rcond=None)
b0, b1, b2, b3 = coeffs  # intercept, irradiance, temperature, humidity

# R^2
y_pred_train = X_design @ coeffs
ss_res = np.sum((y - y_pred_train) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r_squared = 1 - ss_res / ss_tot

print("Model: Power (kW) = b0 + b1*Irradiance + b2*Temperature + b3*Humidity")
print(f"  b0 (Intercept)        = {b0:.6f}")
print(f"  b1 (Irradiance coef.) = {b1:.6f}")
print(f"  b2 (Temperature coef.)= {b2:.6f}")
print(f"  b3 (Humidity coef.)   = {b3:.6f}")
print(f"  R^2 (train fit)       = {r_squared:.4f}")
print()

# ---------------------------------------------------------------
# 3. Build next-day weather forecast
#    Default: persistence -> reuse today's hourly weather pattern.
#    Replace `weather_forecast` with real forecast data if you have it.
# ---------------------------------------------------------------
weather_forecast = df[["Irradiance", "Temperature", "Humidity"]].copy()
weather_forecast["Hour"] = pd.to_datetime(df["Timestamp"]).dt.strftime("%-I %p")

# ---------------------------------------------------------------
# 4. Predict next-day power (clip negatives to 0)
# ---------------------------------------------------------------
X_forecast = np.column_stack([
    np.ones(len(weather_forecast)),
    weather_forecast["Irradiance"],
    weather_forecast["Temperature"],
    weather_forecast["Humidity"],
])
predicted_power = np.clip(X_forecast @ coeffs, a_min=0, a_max=None)

forecast_df = pd.DataFrame({
    "Hour": weather_forecast["Hour"],
    "Irradiance (W/m2)": weather_forecast["Irradiance"],
    "Temperature (C)": weather_forecast["Temperature"],
    "Humidity (%)": weather_forecast["Humidity"],
    "Predicted Power (kW)": predicted_power.round(2),
})

print("24-Hour Power Forecast (Next Day):")
print(forecast_df.to_string(index=False))
print()
print(f"Total predicted energy: {predicted_power.sum():.2f} kWh")
print(f"Peak predicted power:   {predicted_power.max():.2f} kW "
      f"at {forecast_df.loc[predicted_power.argmax(), 'Hour']}")

# ---------------------------------------------------------------
# 5. Save results
# ---------------------------------------------------------------
forecast_df.to_excel("next_day_forecast.xlsx", index=False)
print("\nSaved forecast to next_day_forecast.xlsx")
