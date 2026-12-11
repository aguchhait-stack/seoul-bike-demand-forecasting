"""Checks that the data and features follow the project rules."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_hourly, load_raw
from src.features import (
    TARGET, WEATHER_FEATURES, add_calendar_features, add_lag_features, make_xy,
    perfect_weather_columns, real_forecast_columns, split_chronological,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "SeoulBikeData.csv"


@pytest.fixture(scope="module")
def built():
    df = add_lag_features(add_calendar_features(load_hourly(DATA_PATH)))
    X, y = make_xy(df)
    return df, X, y


def test_closed_hours_are_nan_not_filled():
    raw = load_raw(DATA_PATH)
    hourly = load_hourly(DATA_PATH)
    assert hourly[TARGET].isna().sum() == (raw["Functioning Day"] == "No").sum()


def test_lags_are_taken_from_the_full_hourly_timeline(built):
    df, X, _ = built
    sample = X.index[::500]
    for lag in (24, 168):
        expected = df.loc[sample - pd.Timedelta(hours=lag), TARGET].to_numpy()
        assert (X.loc[sample, f"{TARGET}_lag_{lag}"].to_numpy() == expected).all()


def test_no_kept_row_uses_a_closed_hour_as_lag(built):
    df, X, _ = built
    for lag in (24, 168):
        assert df.loc[X.index - pd.Timedelta(hours=lag), TARGET].notna().all()


def test_no_missing_values_in_features_or_target(built):
    _, X, y = built
    assert not X.isna().any().any()
    assert not y.isna().any()


def test_split_is_chronological_and_80_20(built):
    _, X, y = built
    X_train, X_test, y_train, y_test = split_chronological(X, y)
    assert X_train.index.max() < X_test.index.min()
    assert abs(len(X_train) / len(X) - 0.80) < 0.001
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)


def test_real_forecast_has_no_same_hour_weather(built):
    _, X, _ = built
    A = real_forecast_columns(X)
    assert not set(WEATHER_FEATURES) & set(A.columns)
    assert set(perfect_weather_columns(X).columns) - set(A.columns) == set(WEATHER_FEATURES)


def test_feature_counts(built):
    _, X, _ = built
    assert real_forecast_columns(X).shape[1] == 22
    assert perfect_weather_columns(X).shape[1] == 30


def test_seasons_dropped_and_holiday_is_one_dummy(built):
    _, X, _ = built
    assert "Seasons" not in X.columns
    assert "Holiday" not in X.columns
    assert len([c for c in X.columns if c.startswith("Holiday_")]) == 1
