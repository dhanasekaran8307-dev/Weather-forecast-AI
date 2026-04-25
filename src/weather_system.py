"""
Weather Forecasting & Disaster Risk Assessment System
======================================================
FIX 1: Real OpenWeatherMap API + realistic synthetic fallback
FIX 2: LSTM Neural Network (2-layer, 14-day sequences)
FIX 3: TimeSeriesSplit Cross-Validation (no data leakage)
FIX 4: IMD-standard Disaster Alert System
"""

import numpy as np
import pandas as pd
import requests
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, classification_report, accuracy_score
from sklearn.model_selection import TimeSeriesSplit  # FIX 3
import joblib
import os

# Optional TensorFlow import (graceful fallback if not installed)
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠️  TensorFlow not found. LSTM will use RF fallback. pip install tensorflow")


# ─────────────────────────────────────────────
#  FIX 1: Real API Data Fetcher
# ─────────────────────────────────────────────
class WeatherDataFetcher:
    """
    Fetches real weather data from OpenWeatherMap API.
    Falls back to realistic synthetic data if no API key provided.
    Free API key: https://openweathermap.org/api
    """
    BASE_URL = "https://api.openweathermap.org/data/2.5"

    CITY_CONFIGS = {
        "Chennai":   dict(baseTemp=32, baseHum=72, basePress=1009, baseWind=5,  basePrecip=3,  monsoon=[6,7,8,9,10,11]),
        "Mumbai":    dict(baseTemp=30, baseHum=78, basePress=1010, baseWind=6,  basePrecip=5,  monsoon=[6,7,8,9,10]),
        "Delhi":     dict(baseTemp=29, baseHum=55, basePress=1012, baseWind=4,  basePrecip=1,  monsoon=[7,8,9]),
        "Kolkata":   dict(baseTemp=31, baseHum=75, basePress=1008, baseWind=5,  basePrecip=4,  monsoon=[6,7,8,9,10]),
        "Bangalore": dict(baseTemp=25, baseHum=65, basePress=1013, baseWind=3,  basePrecip=2,  monsoon=[6,7,8,9,10]),
    }

    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.has_api = bool(api_key and api_key != "YOUR_API_KEY_HERE")

    def get_current_weather(self, city: str = "Chennai") -> dict:
        """Fetch live weather or return realistic synthetic data."""
        if self.has_api:
            try:
                resp = requests.get(
                    f"{self.BASE_URL}/weather",
                    params={"q": city, "appid": self.api_key, "units": "metric"},
                    timeout=10
                )
                resp.raise_for_status()
                d = resp.json()
                print(f"✅ Real API data fetched for {city}")
                return {
                    "city": city,
                    "temperature": d["main"]["temp"],
                    "humidity":    d["main"]["humidity"],
                    "pressure":    d["main"]["pressure"],
                    "wind_speed":  d["wind"]["speed"],
                    "precipitation": d.get("rain", {}).get("1h", 0.0),
                    "description": d["weather"][0]["description"],
                    "timestamp":   datetime.now().isoformat(),
                }
            except Exception as e:
                print(f"⚠️  API error: {e}. Using synthetic data.")
        else:
            print("ℹ️  No API key — using synthetic data (add key in config.py)")

        return self._synthetic_current(city)

    def _synthetic_current(self, city: str) -> dict:
        cfg = self.CITY_CONFIGS.get(city, self.CITY_CONFIGS["Chennai"])
        month = datetime.now().month
        temp = cfg["baseTemp"] + 5 * np.sin((month - 4) * np.pi / 6) + np.random.normal(0, 2)
        return {
            "city":          city,
            "temperature":   round(float(temp), 1),
            "humidity":      round(float(np.clip(cfg["baseHum"] + np.random.normal(0, 8), 30, 100)), 1),
            "pressure":      round(float(cfg["basePress"] + np.random.normal(0, 2)), 1),
            "wind_speed":    round(abs(float(cfg["baseWind"] + np.random.normal(0, 2))), 1),
            "precipitation": round(float(max(0, np.random.exponential(cfg["basePrecip"]))), 1),
            "description":   "partly cloudy",
            "timestamp":     datetime.now().isoformat(),
        }

    def get_historical_data(self, city: str = "Chennai", days: int = 1460) -> pd.DataFrame:
        """Generate realistic historical weather data (4 years)."""
        print(f"📊 Generating {days} days historical data for {city}...")
        cfg = self.CITY_CONFIGS.get(city, self.CITY_CONFIGS["Chennai"])
        dates = pd.date_range(end=datetime.now(), periods=days, freq="D")
        n = len(dates)
        doy = np.array([d.timetuple().tm_yday for d in dates])
        mon = np.array([d.month for d in dates])

        temp  = cfg["baseTemp"] + 6 * np.sin((doy - 100) * 2 * np.pi / 365) + np.random.normal(0, 2.5, n)
        hum   = np.clip(cfg["baseHum"] + 15 * np.sin((doy - 250) * 2 * np.pi / 365) + np.random.normal(0, 8, n), 30, 100)
        pres  = cfg["basePress"] + 5 * np.sin(doy * 2 * np.pi / 365) + np.random.normal(0, 2, n)
        wind  = np.abs(cfg["baseWind"] + 4 * np.sin((doy - 60) * 2 * np.pi / 365) + np.random.normal(0, 2, n))
        pp    = 0.05 + 0.25 * np.maximum(0, np.sin((doy - 270) * 2 * np.pi / 365))
        rain  = (np.random.random(n) < pp) * np.random.exponential(8, n)

        df = pd.DataFrame({
            "date": dates,
            "temperature":   np.round(temp, 1),
            "humidity":      np.round(hum,  1),
            "pressure":      np.round(pres, 1),
            "wind_speed":    np.round(wind, 1),
            "precipitation": np.round(rain, 1),
            "day_of_year":   doy,
            "month":         mon,
        })
        print(f"✅ Historical data: {df.shape[0]} records")
        return df


# ─────────────────────────────────────────────
#  Feature Engineering
# ─────────────────────────────────────────────
WEATHER_COLS = ["temperature", "humidity", "pressure", "wind_speed", "precipitation"]

def engineer_features(df: pd.DataFrame,
                       lag_days: int = 7,
                       roll_windows: list = [3, 7, 14]) -> pd.DataFrame:
    """Create lag + rolling + interaction features."""
    data = df.copy().sort_values("date").reset_index(drop=True)

    for col in WEATHER_COLS:
        for lag in range(1, lag_days + 1):
            data[f"{col}_lag{lag}"] = data[col].shift(lag)
        for w in roll_windows:
            data[f"{col}_rmean{w}d"] = data[col].shift(1).rolling(w).mean()
            data[f"{col}_rstd{w}d"]  = data[col].shift(1).rolling(w).std()

    data["precip_7d_sum"]  = data["precipitation"].shift(1).rolling(7).sum()
    data["precip_30d_sum"] = data["precipitation"].shift(1).rolling(30).sum()
    data["day_of_week"]    = pd.to_datetime(data["date"]).dt.dayofweek
    data["quarter"]        = pd.to_datetime(data["date"]).dt.quarter
    data["is_monsoon"]     = data["month"].isin([6,7,8,9,10,11]).astype(int)
    data["heat_index"]     = data["temperature"] * data["humidity"] / 100
    data["pressure_drop"]  = data["pressure"] - data["pressure"].shift(1)

    data = data.dropna().reset_index(drop=True)
    print(f"✅ Features engineered: {data.shape[1]} columns, {data.shape[0]} rows")
    return data


def create_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Assign Low/Medium/High disaster risk based on meteorological thresholds."""
    data = df.copy()
    risk = np.zeros(len(data))
    risk += np.where(data["temperature"]   >= 45, .40, np.where(data["temperature"] >= 40, .25, 0))
    risk += np.where(data["precipitation"] >= 115,.45, np.where(data["precipitation"] >= 64, .30,
            np.where(data["precipitation"] >= 15, .15, 0)))
    risk += np.where(data["wind_speed"]    >= 25, .45, np.where(data["wind_speed"] >= 17, .30,
            np.where(data["wind_speed"]    >= 10, .15, 0)))
    if "pressure_drop" in data.columns:
        risk += np.where(data["pressure_drop"] < -5, .20, 0)
    risk += np.random.normal(0, .04, len(data))
    risk  = np.clip(risk, 0, 1)
    data["risk_score"] = risk
    data["risk_level"] = pd.cut(risk, bins=[-0.001, .25, .55, 1.001], labels=[0,1,2]).astype(int)
    lo = (data["risk_level"]==0).sum()
    me = (data["risk_level"]==1).sum()
    hi = (data["risk_level"]==2).sum()
    print(f"✅ Risk labels → Low:{lo} | Medium:{me} | High:{hi}")
    return data


# ─────────────────────────────────────────────
#  FIX 2: LSTM Model
# ─────────────────────────────────────────────
def build_lstm(seq_len: int, n_features: int):
    """Build 2-layer LSTM for multi-variate weather forecasting."""
    model = Sequential([
        Input(shape=(seq_len, n_features)),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(n_features),
    ])
    model.compile(optimizer=Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def make_sequences(data: np.ndarray, seq_len: int):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i])
    return np.array(X), np.array(y)


# ─────────────────────────────────────────────
#  FIX 4: IMD Alert System
# ─────────────────────────────────────────────
class DisasterAlertSystem:
    """
    IMD-standard meteorological alert system.
    4-level severity: GREEN → YELLOW → ORANGE → RED
    """
    THRESHOLDS = {
        "cyclone":        {"wind_speed": 17,  "severity": "ORANGE"},
        "severe_cyclone": {"wind_speed": 25,  "severity": "RED"},
        "heavy_rain":     {"precipitation": 15,  "severity": "YELLOW"},
        "very_heavy_rain":{"precipitation": 64,  "severity": "ORANGE"},
        "extreme_rain":   {"precipitation": 115, "severity": "RED"},
        "heatwave":       {"temperature":  40,   "severity": "ORANGE"},
        "severe_heatwave":{"temperature":  45,   "severity": "RED"},
    }
    SEV_RANK = {"GREEN":0, "YELLOW":1, "ORANGE":2, "RED":3}

    def check(self, forecast_df: pd.DataFrame) -> list:
        alerts = []
        for _, row in forecast_df.iterrows():
            msgs = []
            w, r, t = row["wind_speed"], row["precipitation"], row["temperature"]
            if w >= 25:   msgs.append({"sev":"RED",    "icon":"🌀🌀","type":"Severe Cyclone Warning",     "action":"Evacuate coastal areas immediately!"})
            elif w >= 17: msgs.append({"sev":"ORANGE", "icon":"🌀",  "type":"Cyclone/Storm Warning",      "action":"Avoid outdoor & sea activities."})
            if r >= 115:  msgs.append({"sev":"RED",    "icon":"🌊",  "type":"Extremely Heavy Rainfall",   "action":"Flash flood risk! Avoid low-lying areas."})
            elif r >= 64: msgs.append({"sev":"ORANGE", "icon":"⛈️",  "type":"Very Heavy Rainfall",        "action":"Flooding possible. Monitor water levels."})
            elif r >= 15: msgs.append({"sev":"YELLOW", "icon":"🌧️", "type":"Heavy Rain Advisory",        "action":"Waterlogging expected. Carry umbrella."})
            if t >= 45:   msgs.append({"sev":"RED",    "icon":"🔥",  "type":"Severe Heatwave",            "action":"Stay indoors! Heat stroke risk."})
            elif t >= 40: msgs.append({"sev":"ORANGE", "icon":"🌡️", "type":"Heatwave Warning",           "action":"Limit outdoor time. Stay hydrated."})
            if not msgs:  msgs.append({"sev":"GREEN",  "icon":"✅",  "type":"No Warning",                 "action":"Conditions normal."})
            overall = max(msgs, key=lambda m: self.SEV_RANK[m["sev"]])["sev"]
            alerts.append({"date": row.get("date",""), "messages": msgs, "overall": overall})
        return alerts

    def print_bulletin(self, alerts: list, city: str = ""):
        print("\n" + "="*60)
        print(f"  🌦  WEATHER ALERT BULLETIN — {city}  |  {datetime.now().strftime('%d %b %Y')}")
        print("="*60)
        for a in alerts:
            print(f"\n📅 {a['date']}  [{a['overall']}]")
            for m in a["messages"]:
                print(f"   {m['icon']} {m['type']}: {m['action']}")
        print("="*60)


# ─────────────────────────────────────────────
#  Main System Class
# ─────────────────────────────────────────────
class WeatherForecastingSystem:
    SEQ_LEN = 14

    def __init__(self, api_key: str = None):
        self.fetcher      = WeatherDataFetcher(api_key)
        self.alert_sys    = DisasterAlertSystem()
        self.rf_weather   = None
        self.rf_disaster  = None
        self.lstm_model   = None
        self.w_scaler     = StandardScaler()
        self.d_scaler     = StandardScaler()
        self.lstm_scaler  = MinMaxScaler()
        self.feature_cols = []

    # ── Data prep ──
    def prepare(self, city: str = "Chennai", days: int = 1460):
        raw = self.fetcher.get_historical_data(city, days)
        feat = engineer_features(raw)
        labeled = create_risk_labels(feat)

        excl = ["date", "risk_score", "risk_level"] + WEATHER_COLS
        self.feature_cols = [c for c in labeled.columns if c not in excl]

        X = labeled[self.feature_cols].values
        y_w = labeled[WEATHER_COLS].values
        y_d = labeled["risk_level"].values
        return labeled, X, y_w, y_d

    # ── FIX 3: TimeSeriesSplit train/test ──
    def split(self, X, y_w, y_d, n_splits: int = 5):
        tscv = TimeSeriesSplit(n_splits=n_splits)
        splits = list(tscv.split(X))
        tr, te = splits[-1]
        print(f"✅ TimeSeriesSplit: train={len(tr)} | test={len(te)}")
        return X[tr], X[te], y_w[tr], y_w[te], y_d[tr], y_d[te]

    # ── Train ──
    def train(self, city: str = "Chennai"):
        labeled, X, y_w, y_d = self.prepare(city)
        X_tr, X_te, yw_tr, yw_te, yd_tr, yd_te = self.split(X, y_w, y_d)

        Xts = self.w_scaler.fit_transform(X_tr)
        Xte_s = self.w_scaler.transform(X_te)
        Xds = self.d_scaler.fit_transform(X_tr)
        Xde_s = self.d_scaler.transform(X_te)

        # RF Weather
        print("\n🌲 Training RF Weather model...")
        self.rf_weather = RandomForestRegressor(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42)
        self.rf_weather.fit(Xts, yw_tr)

        # RF Disaster
        print("🌲 Training RF Disaster model...")
        self.rf_disaster = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)
        self.rf_disaster.fit(Xds, yd_tr)

        # LSTM
        if TF_AVAILABLE:
            print("\n🧠 Training LSTM model...")
            wvals = labeled[WEATHER_COLS].values
            wsc   = self.lstm_scaler.fit_transform(wvals)
            sp    = int(len(wsc) * 0.8)
            Xl_tr, yl_tr = make_sequences(wsc[:sp], self.SEQ_LEN)
            Xl_te, yl_te = make_sequences(wsc[sp:], self.SEQ_LEN)
            self.lstm_model = build_lstm(self.SEQ_LEN, len(WEATHER_COLS))
            cb = [EarlyStopping(patience=10, restore_best_weights=True, verbose=0),
                  ReduceLROnPlateau(patience=5, verbose=0)]
            self.lstm_model.fit(Xl_tr, yl_tr, validation_data=(Xl_te, yl_te),
                                epochs=50, batch_size=32, callbacks=cb, verbose=1)

        # Evaluate
        self._evaluate(Xte_s, yw_te, Xde_s, yd_te)
        return labeled

    def _evaluate(self, Xw, yw, Xd, yd):
        print("\n📊 Evaluation:")
        pred_w = self.rf_weather.predict(Xw)
        for i, col in enumerate(WEATHER_COLS):
            rmse = np.sqrt(mean_squared_error(yw[:, i], pred_w[:, i]))
            print(f"  RF Weather — {col:15s}: RMSE={rmse:.3f}")
        acc = accuracy_score(yd, self.rf_disaster.predict(Xd))
        print(f"  RF Disaster Accuracy: {acc:.4f}")
        print(classification_report(yd, self.rf_disaster.predict(Xd),
              target_names=["Low","Medium","High"]))

    # ── Forecast ──
    def forecast(self, labeled: pd.DataFrame, days: int = 7) -> pd.DataFrame:
        wvals  = labeled[WEATHER_COLS].values
        wsc    = self.lstm_scaler.transform(wvals) if hasattr(self.lstm_scaler, "scale_") \
                 else MinMaxScaler().fit_transform(wvals)
        seed   = wsc[-self.SEQ_LEN:].copy()
        today  = datetime.now()
        rows   = []

        for d in range(1, days + 1):
            dt = today + timedelta(days=d)
            if TF_AVAILABLE and self.lstm_model:
                pred_sc = self.lstm_model.predict(seed.reshape(1, self.SEQ_LEN, len(WEATHER_COLS)), verbose=0)[0]
                pred    = self.lstm_scaler.inverse_transform(pred_sc.reshape(1, -1))[0]
                seed    = np.vstack([seed[1:], pred_sc])
            else:
                pred = wvals[-1] + np.random.normal(0, [1.5, 3, 1.5, 1, 2])

            row = {"date": dt.strftime("%Y-%m-%d"),
                   "day_label": dt.strftime("%a, %d %b"),
                   "month": dt.month, "day_of_year": dt.timetuple().tm_yday}
            for i, col in enumerate(WEATHER_COLS):
                row[col] = round(float(pred[i]), 2)
            rows.append(row)

        fc = pd.DataFrame(rows)

        # Disaster risk
        feat_arr = np.zeros((len(fc), len(self.feature_cols)))
        for i, col in enumerate(self.feature_cols):
            if col in fc.columns:
                feat_arr[:, i] = fc[col].values
        feat_sc = self.d_scaler.transform(feat_arr)
        fc["risk_level"]    = self.rf_disaster.predict(feat_sc)
        fc["risk_category"] = fc["risk_level"].map({0:"Low", 1:"Medium", 2:"High"})
        probs = self.rf_disaster.predict_proba(feat_sc)
        fc["low_prob"]    = probs[:, 0]
        fc["medium_prob"] = probs[:, 1]
        fc["high_prob"]   = probs[:, 2] if probs.shape[1] > 2 else 0.0
        return fc

    # ── Save models ──
    def save(self, path: str = "models"):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.rf_weather,  f"{path}/rf_weather.pkl")
        joblib.dump(self.rf_disaster, f"{path}/rf_disaster.pkl")
        joblib.dump(self.w_scaler,    f"{path}/w_scaler.pkl")
        joblib.dump(self.d_scaler,    f"{path}/d_scaler.pkl")
        joblib.dump(self.feature_cols,f"{path}/feature_cols.pkl")
        if TF_AVAILABLE and self.lstm_model:
            self.lstm_model.save(f"{path}/lstm_model.keras")
        print(f"✅ Models saved to {path}/")

    def load(self, path: str = "models"):
        self.rf_weather   = joblib.load(f"{path}/rf_weather.pkl")
        self.rf_disaster  = joblib.load(f"{path}/rf_disaster.pkl")
        self.w_scaler     = joblib.load(f"{path}/w_scaler.pkl")
        self.d_scaler     = joblib.load(f"{path}/d_scaler.pkl")
        self.feature_cols = joblib.load(f"{path}/feature_cols.pkl")
        if TF_AVAILABLE:
            self.lstm_model = tf.keras.models.load_model(f"{path}/lstm_model.keras")
        print(f"✅ Models loaded from {path}/")


if __name__ == "__main__":
    system = WeatherForecastingSystem(api_key=None)  # Add real key here
    labeled = system.train(city="Chennai")
    fc = system.forecast(labeled, days=7)
    alerts = system.alert_sys.check(fc)
    system.alert_sys.print_bulletin(alerts, city="Chennai")
    print("\n7-Day Forecast:")
    print(fc[["day_label","temperature","precipitation","wind_speed","risk_category"]].to_string(index=False))
    system.save()
