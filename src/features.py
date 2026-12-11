"""Build features, the chronological split and the two feature sets."""

import pandas as pd

TARGET = "Rented Bike Count"

WEATHER_FEATURES = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]

LAGS = (24, 168)


def add_calendar_features(df):
    """Add hour, weekday and is_weekend from the index."""
    out = df.copy()
    out["hour"] = out.index.hour
    out["weekday"] = out.index.dayofweek
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    return out


def add_lag_features(df):
    """Add 24h and 168h lags of weather and demand.

    The lags are built on the full hourly timeline, so a lag never jumps over a closure.
    """
    out = df.asfreq("h")
    for col in WEATHER_FEATURES + [TARGET]:
        for lag in LAGS:
            out[f"{col}_lag_{lag}"] = out[col].shift(periods=lag)
    return out


def make_xy(df):
    """Drop rows with missing values, drop Seasons, dummy-code Holiday."""
    clean = df.dropna()
    X = clean.drop(columns=[TARGET, "Seasons"])
    X = pd.get_dummies(X, columns=["Holiday"], drop_first=True, dtype=int)
    return X, clean[TARGET]


def split_chronological(X, y, train_frac=0.80):
    """First 80% of rows for training, last 20% for testing."""
    n_train = int(train_frac * len(X))
    return X.iloc[:n_train], X.iloc[n_train:], y.iloc[:n_train], y.iloc[n_train:]


def real_forecast_columns(X):
    """Real forecast: past demand and past weather only (no same-hour weather)."""
    return X.drop(columns=WEATHER_FEATURES)


def perfect_weather_columns(X):
    """Perfect weather: also uses same-hour observed weather."""
    return X.copy()
