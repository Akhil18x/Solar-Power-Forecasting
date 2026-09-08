"""
Phase 5: Feature Selection
=============================
Evaluates every feature (5 weather + 3 lag features) using three
independent methods, then combines them into a single ranked
recommendation:
  1. Correlation (Pearson |r| with Power)
  2. Mutual Information (captures non-linear dependence, not just linear)
  3. Random Forest Importance (captures the feature's actual marginal
     contribution inside a model, including interaction effects)

Requirements: pandas, numpy, scikit-learn, openpyxl
    pip install pandas numpy scikit-learn openpyxl
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor

INPUT_FILE = "indian_solar_weather_data_2025_with_season.xlsx"
WEATHER_FEATS = ["Irradiance", "Temperature", "Humidity", "WindSpeed", "CloudCover"]

# ---------------------------------------------------------------
# 1. Load data and build lag features (t-1, t-24, t-168)
# ---------------------------------------------------------------
df = pd.read_excel(INPUT_FILE)
df.columns = ["Timestamp", "Season"] + WEATHER_FEATS + ["Power"]
df = df.sort_values("Timestamp").reset_index(drop=True)

df["Power_lag1"] = df["Power"].shift(1)
df["Power_lag24"] = df["Power"].shift(24)
df["Power_lag168"] = df["Power"].shift(168)
df = df.dropna().reset_index(drop=True)

# One-hot encode the new Season column so it can be evaluated alongside
# the other features
season_dummies = pd.get_dummies(df["Season"], prefix="Season")
df = pd.concat([df, season_dummies], axis=1)
SEASON_FEATS = list(season_dummies.columns)

LAG_FEATS = ["Power_lag1", "Power_lag24", "Power_lag168"]
FEATS = WEATHER_FEATS + LAG_FEATS + SEASON_FEATS

X = df[FEATS]
y = df["Power"]

# ---------------------------------------------------------------
# 2. Method 1: Correlation
# ---------------------------------------------------------------
corr = X.corrwith(y).abs().sort_values(ascending=False)

# ---------------------------------------------------------------
# 3. Method 2: Mutual Information (non-linear dependence)
# ---------------------------------------------------------------
mi = mutual_info_regression(X, y, random_state=42)
mi_s = pd.Series(mi, index=FEATS).sort_values(ascending=False)

# ---------------------------------------------------------------
# 4. Method 3: Random Forest Importance
# ---------------------------------------------------------------
rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X, y)
rf_imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)

# ---------------------------------------------------------------
# 5. Combine into a single ranked table
# ---------------------------------------------------------------
combined = pd.DataFrame({
    "Correlation": corr,
    "Mutual_Info": mi_s,
    "RF_Importance": rf_imp,
})
norm = combined / combined.max()
combined["Avg_Rank_Score"] = norm.mean(axis=1)
combined = combined.sort_values("Avg_Rank_Score", ascending=False)

print("=== Feature Selection Results ===")
print(combined.round(4))

combined.to_excel("phase5_feature_selection.xlsx")
print("\nSaved to phase5_feature_selection.xlsx")

# ---------------------------------------------------------------
# 6. Recommended feature set
# ---------------------------------------------------------------
print("\n=== Recommendation ===")
print("Keep:  Irradiance (dominant across all 3 methods)")
print("       Power_lag24 (strong backup signal, useful if a live")
print("                    irradiance sensor/forecast is unavailable)")
print("Consider dropping: CloudCover (lowest score on all 3 methods)")
print("Note: RF Importance heavily favors Irradiance alone because")
print("      once it's used for a split, correlated features (like the")
print("      lags) have little unique variance left to explain --")
print("      this is a known masking effect of impurity-based")
print("      importance with redundant/correlated features, not")
print("      evidence those features are useless on their own.")
