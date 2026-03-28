import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs("../../../results/plots", exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────
df = pd.read_csv('../../../data/simulated/ndvi_time_series.csv',
                 index_col='date', parse_dates=True)

CROP       = 'Annual Crop'
series     = df[CROP]
TRAIN_SIZE = 104  # 2 years
train      = series.iloc[:TRAIN_SIZE]
test       = series.iloc[TRAIN_SIZE:]
HORIZON    = len(test)  # 52 weeks ahead

print(f"Crop: {CROP}")
print(f"Train: {len(train)} weeks | Test: {len(test)} weeks")

# ── Stationarity check ────────────────────────────────────────────
def check_stationarity(series):
    result = adfuller(series)
    print(f"\nADF Stationarity Test:")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value:       {result[1]:.4f}")
    print(f"  Stationary:    {'YES' if result[1] < 0.05 else 'NO — needs differencing'}")
    return result[1] < 0.05

is_stationary = check_stationarity(train)

# ── ARIMA ─────────────────────────────────────────────────────────
# d=1 if not stationary (differencing), p=2 (AR terms), q=1 (MA terms)
d = 0 if is_stationary else 1

print(f"\nFitting ARIMA(2,{d},1)...")
arima_model = ARIMA(train, order=(2, d, 1))
arima_fit   = arima_model.fit()

arima_forecast = arima_fit.forecast(steps=HORIZON)
arima_conf     = arima_fit.get_forecast(steps=HORIZON).conf_int()

# Metrics
def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))

def mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))

arima_rmse = rmse(test.values, arima_forecast.values)
arima_mae  = mae(test.values, arima_forecast.values)
print(f"ARIMA — RMSE: {arima_rmse:.4f} | MAE: {arima_mae:.4f}")

# ── Prophet ───────────────────────────────────────────────────────
print(f"\nFitting Prophet...")

# Prophet needs specific column names
prophet_train = pd.DataFrame({
    'ds': train.index,
    'y':  train.values
})

prophet_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode='additive',
    interval_width=0.95
)
prophet_model.fit(prophet_train)

# Forecast
future         = prophet_model.make_future_dataframe(periods=HORIZON, freq='W')
prophet_fc     = prophet_model.predict(future)
prophet_test   = prophet_fc.iloc[TRAIN_SIZE:][['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
prophet_values = prophet_test['yhat'].values

prophet_rmse = rmse(test.values, prophet_values)
prophet_mae  = mae(test.values, prophet_values)
print(f"Prophet — RMSE: {prophet_rmse:.4f} | MAE: {prophet_mae:.4f}")

# ── Plot both ─────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

for ax, forecast, conf_lower, conf_upper, title, color, r, m in zip(
    axes,
    [arima_forecast, prophet_values],
    [arima_conf.iloc[:, 0], prophet_test['yhat_lower']],
    [arima_conf.iloc[:, 1], prophet_test['yhat_upper']],
    [f"ARIMA(2,{d},1)", "Prophet"],
    ['steelblue', 'darkorange'],
    [arima_rmse, prophet_rmse],
    [arima_mae,  prophet_mae]
):
    # Training data
    ax.plot(train.index, train.values,
            color='black', linewidth=1.5, label='Train (known)')
    # Ground truth test
    ax.plot(test.index, test.values,
            color='green', linewidth=1.5, linestyle='--', label='Actual (year 3)')
    # Forecast
    ax.plot(test.index, forecast,
            color=color, linewidth=2, label=f'{title} forecast')
    # Confidence interval
    ax.fill_between(test.index, conf_lower, conf_upper,
                    alpha=0.2, color=color, label='95% CI')
    # Train/test split line
    ax.axvline(train.index[-1], color='gray', linestyle=':', linewidth=1.5)
    ax.text(train.index[-1], 0.85, ' forecast →', fontsize=9, color='gray')

    ax.set_title(f"{title} — RMSE: {r:.4f} | MAE: {m:.4f}", fontsize=12)
    ax.set_ylabel("NDVI")
    ax.set_ylim(0, 1)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

plt.suptitle(f"NDVI Forecasting — {CROP}", fontsize=14)
plt.tight_layout()
plt.savefig("../../../results/plots/arima_prophet_forecast.png", dpi=150)
plt.show()

# ── Summary ───────────────────────────────────────────────────────
print(f"\n{'Model':<10} {'RMSE':>8} {'MAE':>8}")
print("-" * 28)
print(f"{'ARIMA':<10} {arima_rmse:>8.4f} {arima_mae:>8.4f}")
print(f"{'Prophet':<10} {prophet_rmse:>8.4f} {prophet_mae:>8.4f}")
print(f"\nBaseline (predict mean): RMSE={test.std():.4f}")
#---
#Run it and paste the RMSE numbers + share the plot. Then I'll write `lstm.py` which should beat both. The key comparison will be:
#ARIMA   → understands trend, struggles with sharp harvest drop
#Prophet → handles seasonality well, might miss year-to-year variation  
#LSTM    → learns the pattern from sequence, should nail the harvest timing