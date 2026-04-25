"""
Configuration for Weather Forecasting System
============================================
1. Get free API key: https://openweathermap.org/api
2. Replace YOUR_API_KEY_HERE below
3. Run: python src/weather_system.py
"""

# ── OpenWeatherMap API Key ──────────────────
OPENWEATHER_API_KEY = "YOUR_API_KEY_HERE"

# ── Default Settings ────────────────────────
DEFAULT_CITY     = "Chennai"
FORECAST_DAYS    = 7
HISTORY_DAYS     = 1460   # 4 years

# ── Available Cities ────────────────────────
SUPPORTED_CITIES = ["Chennai", "Mumbai", "Delhi", "Kolkata", "Bangalore"]

# ── Model Settings ──────────────────────────
SEQUENCE_LEN     = 14     # Days of history for LSTM
N_SPLITS_CV      = 5      # TimeSeriesSplit folds
RF_N_ESTIMATORS  = 200
LSTM_EPOCHS      = 50
LSTM_BATCH_SIZE  = 32

# ── IMD Alert Thresholds (m/s, mm, °C) ──────
CYCLONE_WIND          = 17
SEVERE_CYCLONE_WIND   = 25
HEAVY_RAIN_MM         = 15
VERY_HEAVY_RAIN_MM    = 64
EXTREME_RAIN_MM       = 115
HEATWAVE_TEMP         = 40
SEVERE_HEATWAVE_TEMP  = 45
