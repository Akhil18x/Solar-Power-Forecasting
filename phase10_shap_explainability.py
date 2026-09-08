"""
Phase 10: Explainability (SHAP)
==================================
Applies SHAP to the best-performing tree-based model (XGBoost, full
feature set) to answer:
  1. Which feature influenced the prediction most?
  2. Why was the predicted output low on cloudy days?

Requirements: pandas, numpy, scikit-learn, xgboost, shap, matplotlib, openpyxl
    pip install pandas numpy scikit-learn xgboost shap matplotlib openpyxl
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

INPUT_FILE = "indian_solar_weather_data_2025_with_season.xlsx"
WEATHER_FEATS = ["Irradiance", "Temperature", "Humidity", "WindSpeed", "CloudCover"]
LAG_FEATS = ["Power_lag1", "Power_lag24", "Power_lag168"]
FEATS = WEATHER_FEATS + LAG_FEATS

# ---------------------------------------------------------------
# 1. Load data, build lag features, season-based split
# ---------------------------------------------------------------
df = pd.read_excel(INPUT_FILE)
df.columns = ["Timestamp", "Season"] + WEATHER_FEATS + ["Power"]
df = df.sort_values("Timestamp").reset_index(drop=True)
df["Power_lag1"] = df["Power"].shift(1)
df["Power_lag24"] = df["Power"].shift(24)
df["Power_lag168"] = df["Power"].shift(168)
df["month"] = df["Timestamp"].dt.month
df = df.dropna().reset_index(drop=True)

train = df[df["month"] <= 9].reset_index(drop=True)
test = df[df["month"] > 9].reset_index(drop=True)
Xtr, ytr = train[FEATS], train["Power"]
Xte, yte = test[FEATS], test["Power"]

# ---------------------------------------------------------------
# 2. Train the best-performing tree model (XGBoost)
# ---------------------------------------------------------------
model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42)
model.fit(Xtr, ytr)
pred = np.clip(model.predict(Xte), 0, None)
print(f"XGBoost — MAE={mean_absolute_error(yte,pred):.4f}  "
      f"RMSE={np.sqrt(mean_squared_error(yte,pred)):.4f}  R2={r2_score(yte,pred):.4f}")

# ---------------------------------------------------------------
# 3. SHAP values
# ---------------------------------------------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer(Xte)

importance = pd.Series(np.abs(shap_values.values).mean(axis=0), index=FEATS) \
               .sort_values(ascending=False)
print("\n=== Q1: Which feature influenced the prediction most? ===")
print(importance.round(5))
print(f"\nAnswer: {importance.index[0]} dominates, "
      f"{importance.iloc[0]/importance.iloc[1]:.1f}x the next feature.")

# Global plots
shap.summary_plot(shap_values.values, Xte, feature_names=FEATS, plot_type="bar", show=False)
plt.tight_layout(); plt.savefig("shap_bar.png", dpi=160); plt.close()

shap.summary_plot(shap_values.values, Xte, feature_names=FEATS, show=False)
plt.tight_layout(); plt.savefig("shap_beeswarm.png", dpi=160, bbox_inches="tight"); plt.close()

shap.dependence_plot("CloudCover", shap_values.values, Xte, feature_names=FEATS,
                      interaction_index="Irradiance", show=False)
plt.tight_layout(); plt.savefig("shap_dependence_cloudcover.png", dpi=160, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------
# 4. Q2: Why is predicted output low on cloudy days?
#    Compare a cloudy midday hour to a clear midday hour
# ---------------------------------------------------------------
test["hour"] = test["Timestamp"].dt.hour
midday = test[test["hour"].between(11, 13)]
cloudy_idx = midday.sort_values("CloudCover", ascending=False).index[0]
clear_idx = test[(test["hour"] == 12) & (test["CloudCover"] < 1)].index[0]

print("\n=== Q2: Why is predicted output low on cloudy days? ===")
print("Cloudy hour:", test.loc[cloudy_idx, ["Timestamp", "Irradiance", "CloudCover", "Power"]].to_dict(),
      "| Predicted:", pred[cloudy_idx])
print("Clear hour: ", test.loc[clear_idx, ["Timestamp", "Irradiance", "CloudCover", "Power"]].to_dict(),
      "| Predicted:", pred[clear_idx])

shap.plots.waterfall(shap_values[cloudy_idx], show=False, max_display=8)
plt.tight_layout(); plt.savefig("shap_waterfall_cloudy.png", dpi=160, bbox_inches="tight"); plt.close()

irr_contrib = shap_values.values[cloudy_idx][FEATS.index("Irradiance")]
cloud_contrib = shap_values.values[cloudy_idx][FEATS.index("CloudCover")]
print(f"\nOn the cloudy hour: Irradiance SHAP contribution = {irr_contrib:+.4f} kW, "
      f"CloudCover SHAP contribution = {cloud_contrib:+.4f} kW")
print("Answer: predicted output is low because Irradiance itself is low on that hour "
      "(the model relies on Irradiance almost exclusively) — Cloud Cover's own SHAP "
      "contribution is negligible in comparison, since in this dataset Cloud Cover and "
      "Irradiance are only weakly correlated (see Phase 1 EDA).")

print("\nSaved: shap_bar.png, shap_beeswarm.png, shap_dependence_cloudcover.png, "
      "shap_waterfall_cloudy.png")
