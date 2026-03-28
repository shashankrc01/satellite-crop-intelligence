import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("../../../data/simulated", exist_ok=True)
os.makedirs("../../../results/plots", exist_ok=True)

np.random.seed(42)

# ── Real NDVI growth curve parameters from literature ─────────────
# Based on Sentinel-2 agricultural monitoring studies
CROP_PROFILES = {
    'Annual Crop': {
        'peak': 0.75, 'base': 0.15,
        'peak_week': 22,   # peaks around week 22 (June)
        'width': 10,       # growing season width in weeks
        'harvest_drop': True
    },
    'Permanent Crop': {
        'peak': 0.65, 'base': 0.25,
        'peak_week': 24,
        'width': 14,
        'harvest_drop': False  # orchards stay greener year round
    },
    'Forest': {
        'peak': 0.85, 'base': 0.55,
        'peak_week': 26,
        'width': 20,
        'harvest_drop': False
    },
    'Pasture': {
        'peak': 0.70, 'base': 0.20,
        'peak_week': 20,
        'width': 12,
        'harvest_drop': False
    },
    'Herbaceous Vegetation': {
        'peak': 0.60, 'base': 0.10,
        'peak_week': 18,
        'width': 10,
        'harvest_drop': False
    }
}

def generate_ndvi_series(profile, n_years=3, noise_std=0.03):
    """
    Generate weekly NDVI time series using Gaussian growth curve.
    Adds realistic noise + inter-year variation.
    """
    weeks_per_year = 52
    total_weeks    = n_years * weeks_per_year
    t = np.arange(total_weeks)
    ndvi = np.zeros(total_weeks)

    for year in range(n_years):
        offset     = year * weeks_per_year
        peak_week  = profile['peak_week'] + offset
        # Add year-to-year variation
        year_peak  = profile['peak'] + np.random.normal(0, 0.03)
        year_base  = profile['base'] + np.random.normal(0, 0.01)

        for week in range(weeks_per_year):
            w = offset + week
            # Gaussian growth curve
            grow = (year_peak - year_base) * np.exp(
                -0.5 * ((week - profile['peak_week']) / profile['width']) ** 2
            )
            ndvi[w] = year_base + grow

            # Post-harvest drop for annual crops
            if profile['harvest_drop'] and week > profile['peak_week'] + 8:
                ndvi[w] = year_base + np.random.normal(0, 0.02)

    # Add realistic sensor noise
    ndvi += np.random.normal(0, noise_std, total_weeks)
    ndvi  = np.clip(ndvi, 0, 1)
    return ndvi

# ── Generate + save all series ────────────────────────────────────
all_series = {}
for crop, profile in CROP_PROFILES.items():
    series = generate_ndvi_series(profile, n_years=3)
    all_series[crop] = series

# Save to CSV
weeks = pd.date_range(start='2021-01-04', periods=52*3, freq='W')
df = pd.DataFrame(all_series, index=weeks)
df.index.name = 'date'
df.to_csv('../../../data/simulated/ndvi_time_series.csv')
print(f"Saved: {df.shape} — {df.shape[0]} weeks x {df.shape[1]} crops")
print(df.describe().round(3))

# ── Visualize ─────────────────────────────────────────────────────
fig, axes = plt.subplots(len(CROP_PROFILES), 1, figsize=(14, 12), sharex=True)

colors = ['steelblue','darkorange','forestgreen','crimson','purple']
for ax, (crop, series) in zip(axes, all_series.items()):
    color = colors[list(CROP_PROFILES.keys()).index(crop)]
    ax.plot(weeks, series, color=color, linewidth=1.5)
    ax.fill_between(weeks, series, alpha=0.2, color=color)
    ax.set_ylabel("NDVI", fontsize=9)
    ax.set_title(crop, fontsize=10)
    ax.set_ylim(0, 1)
    ax.axhline(0.3, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.grid(True, alpha=0.3)

plt.suptitle("Simulated NDVI Time Series — 3 Years Weekly", fontsize=13)
plt.tight_layout()
plt.savefig("../../../results/plots/ndvi_time_series.png", dpi=150)
plt.show()

print("\nData ready for forecasting.")