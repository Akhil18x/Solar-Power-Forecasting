# Solar Power Forecasting — Indian Weather Dataset (2025)

End-to-end solar PV power forecasting project: EDA → literature review → baseline
models → feature engineering → feature selection → model comparison → explainability.

## Dataset

`data/indian_solar_weather_data_2025_with_season.xlsx` — 8,760 hourly records (full
year, 2025) with Irradiance, Temperature, Humidity, Wind Speed, Cloud Cover, Season,
and PV Power Output.

## Project structure

| Folder | Contents |
|---|---|
| `scripts/` | All Python pipelines, one file per phase (see below) |
| `reports/` | Formatted PDF reports (EDA, model evaluation, explainability) |
| `models/` | Trained LSTM / CNN-LSTM weights (PyTorch `.pt`) |
| `results/metrics/` | Excel spreadsheets of model metrics and feature-selection scores |
| `results/figures/` | PNG charts (correlation heatmap, decomposition, diagnostic plots) |

## Pipeline / phases

1. **EDA** (`reports/Solar_Dataset_EDA_Report.pdf`) — structure, quality, univariate
   stats, time-series decomposition, correlation, outliers, VIF, target analysis.
   Verdict: clean, gap-free, physically consistent dataset; likely synthetic given
   the near-perfect Irradiance→Power relationship (r = 0.998).
2. **Literature review** — ML/LSTM/CNN-LSTM solar forecasting papers (see project
   notes; not code-based).
3. **Baseline models** (`scripts/phase1_single_day_baseline.py`,
   `scripts/phase2_fullyear_baseline.py`) — linear regression baselines, single-day
   and full-year, with season-based train/test split (train Jan–Sep, test Oct–Dec).
4. **Day-ahead sequence models** (`scripts/phase3_lstm_cnnlstm.py`) — LSTM and
   CNN-LSTM predicting a full 24-hour power curve from 24 hours of weather.
5. **Lag features + full model comparison** (`scripts/phase4_rf_xgb_lstm_cnnlstm.py`)
   — time-series decomposition, lag features (t-1, t-24, t-168), correlation
   analysis, Random Forest / XGBoost / LSTM / CNN-LSTM comparison.
6. **Feature selection** (`scripts/phase5_feature_selection.py`) — Correlation,
   Mutual Information, and Random Forest importance combined into a single ranked
   recommendation. Result: Irradiance + Power_lag24 capture nearly all the signal.
7. **Model evaluation** (`reports/Phase6_Model_Evaluation_Report.pdf`) — MAE, RMSE,
   MAPE, R² plus Actual-vs-Predicted, residual, and error-distribution plots for
   all four models on the reduced feature set. Ranking: XGBoost > Random Forest >
   LSTM > CNN-LSTM.
8. **Explainability** (`scripts/phase10_shap_explainability.py`,
   `reports/Phase10_Explainability_Report.pdf`) — SHAP analysis of XGBoost.
   Irradiance dominates every prediction; low output on cloudy days traces back to
   low measured Irradiance, not Cloud Cover directly (weak in this dataset).

## Key findings

- **Irradiance is the dominant driver of Power** across every method tested
  (correlation, mutual information, Random Forest importance, and SHAP).
- **Tree-based models (XGBoost, Random Forest) outperform LSTM/CNN-LSTM** on this
  dataset — the Irradiance→Power relationship is close to deterministic, leaving
  little temporal structure for sequence models to exploit.
- **The dataset shows signs of being synthetic** (near-perfect Irradiance/Power
  correlation, Cloud Cover uncorrelated with either) — a caveat worth stating
  before any real-world deployment claim.
- **A lean 2-feature model (Irradiance + Power_lag24)** performs within noise of
  the full 8-feature model, simplifying deployment considerably.

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing results

Run scripts from the `scripts/` folder with `data/` as the working directory (or
adjust `INPUT_FILE` at the top of each script):

```bash
cd scripts
python phase4_rf_xgb_lstm_cnnlstm.py
python phase5_feature_selection.py
python phase10_shap_explainability.py
```

## Next steps

See project discussion for a proposed roadmap toward production deployment,
real-world validation, and portfolio/interview positioning.
