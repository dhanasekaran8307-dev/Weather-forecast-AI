"""
Weather Forecast API Server (Flask)
=====================================
Run: python src/app.py
API: http://localhost:5000
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from weather_system import WeatherForecastingSystem, WeatherDataFetcher, DisasterAlertSystem
from config import OPENWEATHER_API_KEY, SUPPORTED_CITIES

app = Flask(__name__)
CORS(app)  # Allow dashboard HTML to call API

# ── Lazy-load system ──────────────────────────────────────
_system = None

def get_system():
    global _system
    if _system is None:
        _system = WeatherForecastingSystem(api_key=OPENWEATHER_API_KEY)
    return _system


@app.route("/")
def index():
    return jsonify({"status": "Weather Forecast API running", "version": "1.0",
                    "endpoints": ["/forecast/<city>", "/current/<city>", "/cities"]})


@app.route("/cities")
def cities():
    return jsonify({"cities": SUPPORTED_CITIES})


@app.route("/current/<city>")
def current_weather(city):
    if city not in SUPPORTED_CITIES:
        return jsonify({"error": f"City '{city}' not supported"}), 400
    fetcher = WeatherDataFetcher(OPENWEATHER_API_KEY)
    data = fetcher.get_current_weather(city)
    return jsonify(data)


@app.route("/forecast/<city>")
def forecast(city):
    if city not in SUPPORTED_CITIES:
        return jsonify({"error": f"City '{city}' not supported"}), 400
    days = int(request.args.get("days", 7))
    sys_ = get_system()
    labeled = sys_.prepare(city)[0]
    fc = sys_.forecast(labeled, days=days)
    alerts = sys_.alert_sys.check(fc)
    return jsonify({
        "city":     city,
        "forecast": fc.to_dict("records"),
        "alerts":   alerts,
    })


if __name__ == "__main__":
    print("🌦  Weather Forecast API starting on http://localhost:5000")
    app.run(debug=True, port=5000)
