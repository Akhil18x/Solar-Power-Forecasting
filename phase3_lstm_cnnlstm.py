"""
Phase 3: Day-Ahead Solar Power Forecasting with LSTM and CNN-LSTM
====================================================================
Sequence-to-sequence models: given a full day's hourly weather
(Irradiance, Temperature, Humidity, Wind Speed, Cloud Cover — 24 hours),
predict that day's 24 hourly Power output values.

Train: Jan-Sep 2025 (273 days) | Test: Oct-Dec 2025 (92 days, held out)
Same season-based split used in Phase 2's classical ML baselines, so
results are directly comparable to the earlier Linear Regression /
Random Forest numbers.

Requirements: pandas, numpy, torch, scikit-learn, openpyxl
    pip install pandas numpy torch scikit-learn openpyxl
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

torch.manual_seed(42)
np.random.seed(42)

# ---------------------------------------------------------------
# 1. Load and reshape into daily sequences: (days, 24 hours, 5 features)
# ---------------------------------------------------------------
INPUT_FILE = "indian_solar_weather_data_2025.xlsx"
FEATURES = ["Irradiance", "Temperature", "Humidity", "WindSpeed", "CloudCover"]

df = pd.read_excel(INPUT_FILE)
df.columns = ["Timestamp"] + FEATURES + ["Power"]
df["date"] = df["Timestamp"].dt.date
df["month"] = df["Timestamp"].dt.month

X_list, y_list, month_list = [], [], []
for d, day_df in df.groupby("date"):
    day_df = day_df.sort_values("Timestamp")
    if len(day_df) != 24:
        continue
    X_list.append(day_df[FEATURES].to_numpy())
    y_list.append(day_df["Power"].to_numpy())
    month_list.append(day_df["month"].iloc[0])

X = np.stack(X_list)          # (365, 24, 5)
y = np.stack(y_list)          # (365, 24)
months = np.array(month_list)

# Season-based split (same as Phase 2): train Jan-Sep, test Oct-Dec
train_mask = months <= 9
test_mask = months > 9
X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]
print(f"Train days: {len(X_train)}  Test days: {len(X_test)}")

# ---------------------------------------------------------------
# 2. Scale features (fit on train only, apply to both)
# ---------------------------------------------------------------
n_feat = X.shape[2]
scaler = StandardScaler()
X_train_flat = X_train.reshape(-1, n_feat)
scaler.fit(X_train_flat)
X_train_s = scaler.transform(X_train_flat).reshape(X_train.shape)
X_test_s = scaler.transform(X_test.reshape(-1, n_feat)).reshape(X_test.shape)

X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test_s, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)


# ---------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------
class LSTMForecaster(nn.Module):
    """Sequence-to-sequence: 24h weather in -> 24h power out."""
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)          # (batch, 24, hidden)
        out = self.fc(out).squeeze(-1)  # (batch, 24)
        return out


class CNNLSTMForecaster(nn.Module):
    """Conv1D extracts local weather patterns, LSTM captures the daily temporal curve."""
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.conv = nn.Conv1d(n_features, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(32, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)          # (batch, features, 24) for Conv1d
        x = self.relu(self.conv(x))
        x = x.permute(0, 2, 1)          # back to (batch, 24, 32)
        out, _ = self.lstm(x)
        out = self.fc(out).squeeze(-1)
        return out


def train_model(model, X_train, y_train, epochs=300, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"  epoch {epoch+1:4d}  train_loss={loss.item():.5f}")
    return model


def evaluate(name, model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        pred = model(X_test).numpy()
    pred = np.clip(pred, 0, None)
    actual = y_test.numpy()
    mae = mean_absolute_error(actual.flatten(), pred.flatten())
    rmse = np.sqrt(mean_squared_error(actual.flatten(), pred.flatten()))
    r2 = r2_score(actual.flatten(), pred.flatten())
    print(f"{name:15s}  MAE={mae:.4f} kW  RMSE={rmse:.4f} kW  R2={r2:.4f}")
    return pred, mae, rmse, r2


# ---------------------------------------------------------------
# 4. Train + evaluate both models
# ---------------------------------------------------------------
print("\nTraining LSTM...")
lstm_model = LSTMForecaster(n_feat)
train_model(lstm_model, X_train_t, y_train_t)

print("\nTraining CNN-LSTM...")
cnnlstm_model = CNNLSTMForecaster(n_feat)
train_model(cnnlstm_model, X_train_t, y_train_t)

print("\nHeld-out test set results (Oct-Dec, unseen):")
pred_lstm, *_ = evaluate("LSTM", lstm_model, X_test_t, y_test_t)
pred_cnnlstm, *_ = evaluate("CNN-LSTM", cnnlstm_model, X_test_t, y_test_t)

# ---------------------------------------------------------------
# 5. Demo forecast: first held-out test day (Oct 1)
# ---------------------------------------------------------------
demo_actual = y_test[0]
demo_lstm = pred_lstm[0]
demo_cnnlstm = pred_cnnlstm[0]

print("\nExample day-ahead forecast (Oct 1, 2025 — unseen by model):")
print(f"{'Hour':>5s} {'Actual':>8s} {'LSTM':>8s} {'CNN-LSTM':>10s}")
for h in range(24):
    print(f"{h:5d} {demo_actual[h]:8.3f} {demo_lstm[h]:8.3f} {demo_cnnlstm[h]:10.3f}")

# ---------------------------------------------------------------
# 6. Save results
# ---------------------------------------------------------------
results = pd.DataFrame({
    "Hour": range(24),
    "Actual Power (kW)": demo_actual,
    "LSTM Predicted (kW)": demo_lstm.round(3),
    "CNN-LSTM Predicted (kW)": demo_cnnlstm.round(3),
})
results.to_excel("phase3_demo_forecast.xlsx", index=False)
torch.save(lstm_model.state_dict(), "lstm_model.pt")
torch.save(cnnlstm_model.state_dict(), "cnnlstm_model.pt")
print("\nSaved: phase3_demo_forecast.xlsx, lstm_model.pt, cnnlstm_model.pt")
