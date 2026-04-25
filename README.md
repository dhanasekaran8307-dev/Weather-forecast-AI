# 🌦️ WeatherAI — Forecast & Disaster Risk System

[![CI](https://github.com/YOUR_USERNAME/weather-forecast-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/weather-forecast-ai/actions)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

AI-powered 7-day weather forecasting and disaster risk assessment system.  
**Live demo → [YOUR_USERNAME.github.io/weather-forecast-ai](https://YOUR_USERNAME.github.io/weather-forecast-ai)**

![Dashboard Preview](assets/preview.png)

---

## ✅ 4 Gaps Fixed from Original Code

| # | Gap | Fix Applied |
|---|-----|-------------|
| 1 | Synthetic data only | OpenWeatherMap API + realistic seasonal fallback |
| 2 | No deep learning | 2-layer LSTM (128→64 units) with Dropout |
| 3 | Random train/test split | `TimeSeriesSplit` CV — no future data leakage |
| 4 | No alert logic | IMD-standard thresholds, 4-level severity system |

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/weather-forecast-ai.git
cd weather-forecast-ai
pip install -r requirements.txt
```

### 2. (Optional) Add API Key
Edit `src/config.py`:
```python
OPENWEATHER_API_KEY = "your_real_key_here"
```
Get a free key at https://openweathermap.org/api

### 3. Run Python System
```bash
python src/weather_system.py
```

### 4. Open Dashboard
Just open `index.html` in any browser — no server needed!

### 5. (Optional) Run Flask API
```bash
pip install flask flask-cors
python src/app.py
# API available at http://localhost:5000
```

### 6. Run Tests
```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```
weather-forecast-ai/
│
├── index.html                  ← 🌐 Interactive dashboard (open in browser)
├── requirements.txt            ← Python dependencies
├── README.md
│
├── src/
│   ├── weather_system.py       ← Main ML system (all 4 fixes)
│   ├── config.py               ← API keys & settings
│   └── app.py                  ← Flask REST API server
│
├── tests/
│   └── test_weather_system.py  ← Pytest unit tests
│
├── notebooks/                  ← (add Colab notebooks here)
│
├── models/                     ← Saved models after training (auto-created)
│   ├── rf_weather.pkl
│   ├── rf_disaster.pkl
│   └── lstm_model.keras
│
└── .github/
    └── workflows/
        └── ci.yml              ← GitHub Actions CI
```

---

## 🤖 Models

### LSTM (Fix 2)
- Architecture: `Input(14,5) → LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(32) → Dense(5)`
- Input: 14-day rolling window of all 5 weather variables
- Output: Next-day prediction for temperature, humidity, pressure, wind, precipitation
- Callbacks: EarlyStopping + ReduceLROnPlateau

### Random Forest Classifier (Fix 1)
- 200 trees, `class_weight='balanced'`
- Predicts: Low / Medium / High disaster risk
- Features: lag (1–7d), rolling mean/std (3d, 7d, 14d), heat index, pressure drop, monsoon flag

### TimeSeriesSplit CV (Fix 3)
- 5-fold split where each fold's test set is always AFTER the training set
- Replaces `train_test_split(random_state=42)` which causes data leakage in time series

---

## 🚨 Alert System (Fix 4)

Based on India Meteorological Department (IMD) standards:

| Alert | Threshold | Severity |
|-------|-----------|----------|
| Cyclone | Wind ≥ 17 m/s | 🟠 ORANGE |
| Severe Cyclone | Wind ≥ 25 m/s | 🔴 RED |
| Heavy Rain | Precip ≥ 15 mm | 🟡 YELLOW |
| Very Heavy Rain | Precip ≥ 64 mm | 🟠 ORANGE |
| Extreme Rain | Precip ≥ 115 mm | 🔴 RED |
| Heatwave | Temp ≥ 40°C | 🟠 ORANGE |
| Severe Heatwave | Temp ≥ 45°C | 🔴 RED |

---

## 🌐 API Endpoints (Flask)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API status |
| GET | `/cities` | Supported cities |
| GET | `/current/<city>` | Live weather |
| GET | `/forecast/<city>?days=7` | 7-day forecast + alerts |

---

## 🏙️ Supported Cities

Chennai · Mumbai · Delhi · Kolkata · Bangalore

---

## 🔧 Tech Stack

| Layer | Tech |
|-------|------|
| ML Models | scikit-learn, TensorFlow/Keras |
| Data | pandas, numpy |
| API | OpenWeatherMap (optional) |
| Backend | Flask, flask-cors |
| Frontend | Vanilla JS, Chart.js |
| Testing | pytest |
| CI | GitHub Actions |

---

## 📦 Hosting on GitHub Pages

1. Push this repo to GitHub
2. Go to **Settings → Pages**
3. Source: **Deploy from branch → main → / (root)**
4. Wait ~2 min → your dashboard is live at `https://YOUR_USERNAME.github.io/weather-forecast-ai`

---

## 📄 License

MIT — free to use, modify, and distribute.
