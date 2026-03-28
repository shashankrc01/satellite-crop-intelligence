import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs(r"E:\NEW PROJECTS\satellite-crop-intelligence\results\plots", exist_ok=True)
os.makedirs(r"E:\NEW PROJECTS\satellite-crop-intelligence\results\checkpoints", exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN    = 12   # look back 12 weeks to predict next week
HORIZON    = 4    # predict 4 weeks ahead
BATCH_SIZE = 16
EPOCHS     = 100
LR         = 1e-3

print(f"Device: {DEVICE}")

# ── Load data ─────────────────────────────────────────────────────
df = pd.read_csv('../../../data/simulated/ndvi_time_series.csv',
                 index_col='date', parse_dates=True)

CROP       = 'Annual Crop'
series     = df[CROP].values.astype(np.float32)
TRAIN_SIZE = 104

# ── Normalize ─────────────────────────────────────────────────────
train_mean = series[:TRAIN_SIZE].mean()
train_std  = series[:TRAIN_SIZE].std()

def normalize(x): return (x - train_mean) / train_std
def denormalize(x): return x * train_std + train_mean

series_norm = normalize(series)

# ── Sliding window dataset ────────────────────────────────────────
class NDVIDataset(Dataset):
    """
    Sliding window: given SEQ_LEN past values → predict HORIZON future values
    Example with SEQ_LEN=12, HORIZON=4:
      Input:  [w1, w2, ..., w12]
      Target: [w13, w14, w15, w16]
    """
    def __init__(self, data, seq_len, horizon):
        self.X, self.y = [], []
        for i in range(len(data) - seq_len - horizon + 1):
            self.X.append(data[i : i + seq_len])
            self.y.append(data[i + seq_len : i + seq_len + horizon])
        self.X = torch.tensor(np.array(self.X)).unsqueeze(-1)  # (N, seq_len, 1)
        self.y = torch.tensor(np.array(self.y))                # (N, horizon)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

train_series = series_norm[:TRAIN_SIZE]
test_series  = series_norm[TRAIN_SIZE - SEQ_LEN:]  # include lookback

train_ds = NDVIDataset(train_series, SEQ_LEN, HORIZON)
test_ds  = NDVIDataset(test_series,  SEQ_LEN, HORIZON)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

print(f"Train windows: {len(train_ds)} | Test windows: {len(test_ds)}")

# ── LSTM Model ────────────────────────────────────────────────────
class LSTMForecaster(nn.Module):
    """
    2-layer LSTM → FC head
    Hidden state carries temporal memory across the sequence.
    Dropout between layers prevents overfitting on short series.
    """
    def __init__(self, input_size=1, hidden_size=64,
                 num_layers=2, horizon=4, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, horizon)
        )

    def forward(self, x):
        # x: (batch, seq_len, 1)
        lstm_out, _ = self.lstm(x)
        # Take last timestep output only
        last = lstm_out[:, -1, :]  # (batch, hidden_size)
        return self.head(last)     # (batch, horizon)

model     = LSTMForecaster(hidden_size=64, num_layers=2,
                            horizon=HORIZON).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=10, factor=0.5, verbose=False)

total = sum(p.numel() for p in model.parameters())
print(f"LSTM parameters: {total:,}")

# ── Training ──────────────────────────────────────────────────────
history = {'train_loss': [], 'val_loss': []}
best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for X, y in train_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            pred = model(X)
            val_loss += criterion(pred, y).item()

    avg_train = train_loss / len(train_loader)
    avg_val   = val_loss   / len(test_loader)
    history['train_loss'].append(avg_train)
    history['val_loss'].append(avg_val)
    scheduler.step(avg_val)

    if avg_val < best_loss:
        best_loss = avg_val
        torch.save(model.state_dict(),
           r"E:\NEW PROJECTS\satellite-crop-intelligence\results\checkpoints\lstm_best.pth")

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:03d}/{EPOCHS} | "
              f"Train Loss: {avg_train:.5f} | Val Loss: {avg_val:.5f}")

# ── Evaluation ────────────────────────────────────────────────────
model.load_state_dict(torch.load(r"E:\NEW PROJECTS\satellite-crop-intelligence\results\checkpoints\lstm_best.pth"))
model.eval()

# Predict step by step across test set
all_preds, all_targets = [], []
with torch.no_grad():
    for X, y in test_loader:
        X = X.to(DEVICE)
        pred = model(X)
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y.numpy())

all_preds   = denormalize(np.concatenate(all_preds,   axis=0))
all_targets = denormalize(np.concatenate(all_targets, axis=0))

# Use first step of each window for clean time series plot
lstm_pred_series   = all_preds[:, 0]
lstm_target_series = all_targets[:, 0]

def rmse(a, p): return np.sqrt(np.mean((a - p) ** 2))
def mae(a, p):  return np.mean(np.abs(a - p))

lstm_rmse = rmse(lstm_target_series, lstm_pred_series)
lstm_mae  = mae(lstm_target_series,  lstm_pred_series)

print(f"\nLSTM — RMSE: {lstm_rmse:.4f} | MAE: {lstm_mae:.4f}")

# ── Final comparison plot ─────────────────────────────────────────
dates      = pd.date_range(start='2021-01-04', periods=len(series), freq='W')
train_dates = dates[:TRAIN_SIZE]
test_dates  = dates[TRAIN_SIZE:]

# Reload ARIMA + Prophet results for comparison
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

train_vals = series[:TRAIN_SIZE]
test_vals  = series[TRAIN_SIZE:]

# ARIMA
arima_fit  = ARIMA(train_vals, order=(2,1,1)).fit()
arima_fc   = arima_fit.forecast(steps=len(test_vals))
arima_rmse = rmse(test_vals, arima_fc)

# Prophet
prophet_df = pd.DataFrame({'ds': train_dates, 'y': train_vals})
pm = Prophet(yearly_seasonality=True, weekly_seasonality=False,
             daily_seasonality=False, seasonality_mode='additive')
pm.fit(prophet_df)
future     = pm.make_future_dataframe(periods=len(test_vals), freq='W')
prophet_fc = pm.predict(future).iloc[TRAIN_SIZE:]['yhat'].values
prop_rmse  = rmse(test_vals, prophet_fc)

# Plot
fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)

for ax, fc, color, title, r, m in zip(
    axes,
    [arima_fc   , prophet_fc, lstm_pred_series],
    ['steelblue', 'darkorange', 'crimson'],
    [f'ARIMA(2,1,1)', 'Prophet', 'LSTM (2-layer)'],
    [arima_rmse, prop_rmse, lstm_rmse],
    [mae(test_vals, arima_fc), mae(test_vals, prophet_fc), lstm_mae]
):
    ax.plot(train_dates, train_vals, color='black',
            linewidth=1.5, label='Train')
    ax.plot(test_dates,  test_vals,  color='green',
            linewidth=1.5, linestyle='--', label='Actual')
    # Find this line in the plot section:
    ax.plot(test_dates[:len(fc)], fc, color=color,
            linewidth=2, label=f'{title}')
    ax.axvline(train_dates[-1], color='gray', linestyle=':', linewidth=1)
    ax.set_title(f"{title} — RMSE: {r:.4f} | MAE: {m:.4f}", fontsize=11)
    ax.set_ylabel("NDVI")
    ax.set_ylim(0, 1)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

plt.suptitle(f"NDVI Forecasting Comparison — {CROP}", fontsize=14)
plt.tight_layout()
plt.savefig("../../../results/plots/forecasting_comparison.png", dpi=150)
plt.show()

# ── Final summary ─────────────────────────────────────────────────
print(f"\n{'Model':<15} {'RMSE':>8} {'MAE':>8}")
print("-" * 33)
print(f"{'Baseline':<15} {series[TRAIN_SIZE:].std():>8.4f}    —")
print(f"{'ARIMA':<15} {arima_rmse:>8.4f} {mae(test_vals, arima_fc):>8.4f}")
print(f"{'Prophet':<15} {prop_rmse:>8.4f} {mae(test_vals, prophet_fc):>8.4f}")
print(f"{'LSTM':<15} {lstm_rmse:>8.4f} {lstm_mae:>8.4f}")