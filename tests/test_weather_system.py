"""
Unit Tests — Weather Forecasting System
Run: pytest tests/test_weather_system.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
import pandas as pd
from weather_system import (
    WeatherDataFetcher, engineer_features, create_risk_labels,
    WeatherForecastingSystem, DisasterAlertSystem, WEATHER_COLS
)


# ─── Data Fetcher ────────────────────────────────────────
class TestWeatherDataFetcher:
    def test_synthetic_returns_dict(self):
        f = WeatherDataFetcher()
        d = f.get_current_weather("Chennai")
        assert isinstance(d, dict)
        assert "temperature" in d and "humidity" in d

    def test_all_cities(self):
        f = WeatherDataFetcher()
        for city in ["Chennai", "Mumbai", "Delhi", "Kolkata", "Bangalore"]:
            d = f.get_current_weather(city)
            assert d["city"] == city

    def test_historical_shape(self):
        f = WeatherDataFetcher()
        df = f.get_historical_data("Chennai", days=100)
        assert len(df) == 100
        assert all(c in df.columns for c in WEATHER_COLS)

    def test_precipitation_non_negative(self):
        f = WeatherDataFetcher()
        df = f.get_historical_data("Mumbai", days=200)
        assert (df["precipitation"] >= 0).all()


# ─── Feature Engineering ──────────────────────────────────
class TestFeatureEngineering:
    @pytest.fixture
    def sample_df(self):
        f = WeatherDataFetcher()
        return f.get_historical_data("Chennai", days=100)

    def test_lag_columns_created(self, sample_df):
        feat = engineer_features(sample_df)
        assert "temperature_lag1" in feat.columns
        assert "precipitation_lag7" in feat.columns

    def test_rolling_columns_created(self, sample_df):
        feat = engineer_features(sample_df)
        assert "temperature_rmean7d" in feat.columns
        assert "wind_speed_rstd3d"   in feat.columns

    def test_no_nan_after_engineering(self, sample_df):
        feat = engineer_features(sample_df)
        assert not feat.isnull().any().any()

    def test_interaction_features(self, sample_df):
        feat = engineer_features(sample_df)
        assert "heat_index"    in feat.columns
        assert "pressure_drop" in feat.columns
        assert "is_monsoon"    in feat.columns


# ─── Risk Labels ──────────────────────────────────────────
class TestRiskLabels:
    @pytest.fixture
    def labeled_df(self):
        f = WeatherDataFetcher()
        raw  = f.get_historical_data("Chennai", days=200)
        feat = engineer_features(raw)
        return create_risk_labels(feat)

    def test_risk_column_exists(self, labeled_df):
        assert "risk_level" in labeled_df.columns

    def test_risk_values_valid(self, labeled_df):
        assert labeled_df["risk_level"].isin([0, 1, 2]).all()

    def test_all_classes_present(self, labeled_df):
        assert set(labeled_df["risk_level"].unique()) == {0, 1, 2}


# ─── Alert System ─────────────────────────────────────────
class TestDisasterAlertSystem:
    def _make_row(self, temp=30, rain=0, wind=5, pres=1010):
        return pd.DataFrame([{
            "date":"2024-01-01","temperature":temp,"precipitation":rain,
            "wind_speed":wind,"pressure":pres
        }])

    def test_no_warning_normal(self):
        a = DisasterAlertSystem()
        alerts = a.check(self._make_row())
        assert alerts[0]["overall"] == "GREEN"

    def test_cyclone_warning(self):
        a = DisasterAlertSystem()
        alerts = a.check(self._make_row(wind=20))
        assert alerts[0]["overall"] in ["ORANGE", "RED"]

    def test_severe_cyclone(self):
        a = DisasterAlertSystem()
        alerts = a.check(self._make_row(wind=28))
        assert alerts[0]["overall"] == "RED"

    def test_heatwave(self):
        a = DisasterAlertSystem()
        alerts = a.check(self._make_row(temp=42))
        assert alerts[0]["overall"] in ["ORANGE", "RED"]

    def test_extreme_rain(self):
        a = DisasterAlertSystem()
        alerts = a.check(self._make_row(rain=120))
        assert alerts[0]["overall"] == "RED"

    def test_heavy_rain_yellow(self):
        a = DisasterAlertSystem()
        alerts = a.check(self._make_row(rain=20))
        assert alerts[0]["overall"] == "YELLOW"


# ─── System Integration ───────────────────────────────────
class TestWeatherForecastingSystem:
    @pytest.fixture(scope="module")
    def trained_system(self):
        sys_ = WeatherForecastingSystem()
        labeled = sys_.train(city="Chennai")
        return sys_, labeled

    def test_train_returns_dataframe(self, trained_system):
        _, labeled = trained_system
        assert isinstance(labeled, pd.DataFrame)

    def test_forecast_7_rows(self, trained_system):
        sys_, labeled = trained_system
        fc = sys_.forecast(labeled, days=7)
        assert len(fc) == 7

    def test_forecast_has_risk_category(self, trained_system):
        sys_, labeled = trained_system
        fc = sys_.forecast(labeled, days=7)
        assert "risk_category" in fc.columns
        assert fc["risk_category"].isin(["Low","Medium","High"]).all()

    def test_forecast_probabilities_sum_to_1(self, trained_system):
        sys_, labeled = trained_system
        fc = sys_.forecast(labeled, days=7)
        total = fc["low_prob"] + fc["medium_prob"] + fc["high_prob"]
        assert (total.between(0.95, 1.05)).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
