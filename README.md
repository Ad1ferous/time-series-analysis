# Time Series Analysis — Dissolved Oxygen Forecasting

24-hour forecasting of dissolved oxygen in water, with a comparison of 11 forecasting models and three anomaly-detection methods.

**Type:** academic coursework
**Deliverable:** `analysis.ipynb` — full code, EDA and model comparison

## Problem
Water-quality monitoring needs a short-term forecast of dissolved oxygen (mg/L) to plan interventions a day ahead. The task is to produce a stable 24-hour forecast and to know which anomalies deserve attention.

## Data
- Source: Brisbane Water Quality Monitoring Dataset (Kaggle), public dataset.
- Target: `Dissolved Oxygen`, mg/L.
- Raw sampling interval: 30 minutes; resampled to hourly means.
- Scope: last 2,000 hourly observations (~83 days).
- No personal, client or employer data is used.

## Setup
- Horizon: 24 steps ahead (24 hours).
- Validation: rolling-origin cross-validation, `n_windows=3`, `step_size=24`, identical windows for every model.
- Metrics: MAE, RMSE, MAPE, sMAPE.

## Models compared
- Statistical (5): SeasonalNaive, AutoARIMA, AutoETS, Theta, Simple Exponential Smoothing.
- Machine learning (3): RandomForest, LightGBM, XGBoost.
- Deep learning (3): LSTM, GRU, CNN1D.
- Anomaly detection (3): Isolation Forest, STL + IQR, DBSCAN.

## Results

| Model | RMSE | MAE | MAPE (%) | sMAPE (%) |
|---|---|---|---|---|
| RandomForest | 0.3813 | 0.2968 | 4.21 | 4.17 |
| XGBoost | 0.4147 | 0.3116 | 4.49 | 4.42 |
| CNN1D | 0.4310 | 0.3427 | 4.88 | 4.83 |
| LightGBM | 0.4396 | 0.3153 | 4.58 | 4.45 |
| AutoARIMA | 0.4709 | 0.3340 | 4.85 | 4.69 |
| SeasonalNaive | 0.4751 | 0.3375 | 4.91 | 4.75 |

## Decision
The production pipeline uses **AutoARIMA**, not the top-scoring model. Rationale:
- stability and interpretability of the forecast;
- no recursive lag-based forecasting, which accumulates error over a 24-step horizon for the ML models;
- accuracy close to the best model (RMSE 0.471 vs 0.381) at lower complexity.

Held-out performance of the selected pipeline: RMSE 0.4709, MAE 0.3340, MAPE ≈ 4.8%. The forecast reproduces the daily cycle without diverging over 24 steps; inference takes under one second on CPU.

## Findings
- EDA confirmed daily seasonality and stationarity of the series.
- Tree ensembles scored best on raw accuracy; the gap to the statistical baseline is modest.
- Isolation Forest with 5% contamination produced a plausible outlier share for this series.

## Limitations
Single series and a single location; ~83 days of hourly data; no external regressors. ML models rely on recursive forecasting at this horizon. Academic prototype, not a production service.

## Stack
Python. Statistical, gradient-boosting and deep-learning model families; exact libraries and versions are listed in `analysis.ipynb`.
