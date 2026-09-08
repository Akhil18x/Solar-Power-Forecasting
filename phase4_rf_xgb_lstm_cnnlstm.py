"""
Phase 4: Model Comparison with Lag Features
==============================================
Pipeline: Time-series decomposition -> Lag features (t-1, t-24, t-168) ->
Correlation analysis -> Random Forest -> XGBoost -> LSTM -> CNN-LSTM

All models use the same season-based split (train Jan-Sep, test Oct-Dec,
held out) for fair, direct comparison.

Requirements: pandas, numpy, scikit-learn, xgboost, torch, statsmodels, openpyxl
    pip install pandas numpy scikit-learn xgboost torch statsmodels openpyxl
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from statsmodels.tsa.seasonal import seasonal_decompose

torch.manual_seed(42)
np.random.seed(42)

INPUT_FILE = "indian_solar_weather_data_2025.xlsx"
WEATHER_FEATS = ["Irradiance", "Temperature", "Humidity", "WindSpeed", "CloudCover"]
LAG_FEATS = ["Power_lag1", "Power_lag24", "Power_lag168"]
ALL_FEATS = WEATHER_FEATS + LAG_FEATS

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_excel(INPUT_FILE)
df.columns = ["Timestamp"] + WEATHER_FEATS + ["Power"]
df = df.sort_values("Timestamp").reset_index(drop=True)

# ---------------------------------------------------------------
# 2. Time-series decomposition (additive, daily period=24)
# ---------------------------------------------------------------
ts = df.set_index("Timestamp")["Power"].asfreq("h")
decomp = seasonal_decompose(ts, model="additive", period=24)
print("=== Time-Series Decomposition (period=24h) ===")
print(f"Trend range:     {decomp.trend.min():.3f} to {decomp.trend.max():.3f} kW")
print(f"Seasonal range:  {decomp.seasonal.min():.3f} to {decomp.seasonal.max():.3f} kW")
print(f"Residual std:    {decomp.resid.std():.3f} kW\n")

# ---------------------------------------------------------------
# 3. Lag features
# ---------------------------------------------------------------
df["Power_lag1"] = df["Power"].shift(1)
df["Power_lag24"] = df["Power"].shift(24)
df["Power_lag168"] = df["Power"].shift(168)
df["month"] = df["Timestamp"].dt.month
df["date"] = df["Timestamp"].dt.date
df = df.dropna().reset_index(drop=True)
print(f"After creating lag features: {len(df)} rows (dropped first 168h/7 days)\n")

# ---------------------------------------------------------------
# 4. Correlation analysis
# ---------------------------------------------------------------
print("=== Correlation with Power ===")
corr = df[ALL_FEATS + ["Power"]].corr()["Power"].sort_values(ascending=False)
print(corr.round(3), "\n")

# ---------------------------------------------------------------
# 5. Season-based train/test split (same as earlier phases)
# ---------------------------------------------------------------
train = df[df["month"] <= 9]
test = df[df["month"] > 9]
print(f"Train rows: {len(train)}  Test rows: {len(test)}\n")

Xtr, ytr = train[ALL_FEATS], train["Power"]
Xte, yte = test[ALL_FEATS], test["Power"]

results = {}

def evaluate(name, y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:15s}  MAE={mae:.4f} kW  RMSE={rmse:.4f} kW  R2={r2:.4f}")
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    return mae, rmse, r2

# ---------------------------------------------------------------
# 6. Random Forest
# ---------------------------------------------------------------
print("=== Model 1: Random Forest ===")
rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(Xtr, ytr)
pred_rf = rf.predict(Xte)
evaluate("Random Forest", yte, pred_rf)

# ---------------------------------------------------------------
# 7. XGBoost
# ---------------------------------------------------------------
print("\n=== Model 2: XGBoost ===")
xgb_model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42)
xgb_model.fit(Xtr, ytr)
pred_xgb = xgb_model.predict(Xte)
evaluate("XGBoost", yte, pred_xgb)

# ---------------------------------------------------------------
# 8. Build daily sequences (24h, 8 features) for LSTM / CNN-LSTM
# ---------------------------------------------------------------
X_list, y_list, month_list = [], [], []
for d, day_df in df.groupby("date"):
    day_df = day_df.sort_values("Timestamp")
    if len(day_df) != 24:
        continue
    X_list.append(day_df[ALL_FEATS].to_numpy())
    y_list.append(day_df["Power"].to_numpy())
    month_list.append(day_df["month"].iloc[0])

X_seq = np.stack(X_list)
y_seq = np.stack(y_list)
months_seq = np.array(month_list)

train_mask = months_seq <= 9
test_mask = months_seq > 9
X_seq_train, y_seq_train = X_seq[train_mask], y_seq[train_mask]
X_seq_test, y_seq_test = X_seq[test_mask], y_seq[test_mask]

n_feat = X_seq.shape[2]
scaler = StandardScaler()
X_seq_train_s = scaler.fit_transform(X_seq_train.reshape(-1, n_feat)).reshape(X_seq_train.shape)
X_seq_test_s = scaler.transform(X_seq_test.reshape(-1, n_feat)).reshape(X_seq_test.shape)

X_train_t = torch.tensor(X_seq_train_s, dtype=torch.float32)
y_train_t = torch.tensor(y_seq_train, dtype=torch.float32)
X_test_t = torch.tensor(X_seq_test_s, dtype=torch.float32)
y_test_t = torch.tensor(y_seq_test, dtype=torch.float32)


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out).squeeze(-1)


class CNNLSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.conv = nn.Conv1d(n_features, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(32, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv(x))
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out).squeeze(-1)


def train_model(model, X, y, epochs=300, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
    return model


def evaluate_seq(name, model, X, y_true_2d):
    model.eval()
    with torch.no_grad():
        pred = model(X).numpy()
    return evaluate(name, y_true_2d.flatten(), pred.flatten()), pred


# ---------------------------------------------------------------
# 9. LSTM
# ---------------------------------------------------------------
print("\n=== Model 3: LSTM (sequence-to-sequence, 24h in -> 24h out) ===")
lstm_model = LSTMForecaster(n_feat)
train_model(lstm_model, X_train_t, y_train_t)
_, pred_lstm = evaluate_seq("LSTM", lstm_model, X_test_t, y_seq_test)

# ---------------------------------------------------------------
# 10. CNN-LSTM
# ---------------------------------------------------------------
print("\n=== Model 4: CNN-LSTM ===")
cnnlstm_model = CNNLSTMForecaster(n_feat)
train_model(cnnlstm_model, X_train_t, y_train_t)
_, pred_cnnlstm = evaluate_seq("CNN-LSTM", cnnlstm_model, X_test_t, y_seq_test)

# ---------------------------------------------------------------
# 11. Final comparison table
# ---------------------------------------------------------------
print("\n=== Final Model Comparison (held-out Oct-Dec test set) ===")
res_df = pd.DataFrame(results).T
print(res_df.round(4))
res_df.to_excel("phase4_model_comparison.xlsx")
print("\nSaved comparison to phase4_model_comparison.xlsx")
