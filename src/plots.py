"""All figures. Each function saves a PNG with savefig()."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("bmh")
TEAL, ORANGE, GRAY = "teal", "orange", "gray"


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_first_week(y_test, pred_A, pred_B, path):
    """Actual demand vs both forecasts for the first 7 test days."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    idx = y_test.index[:168]
    ax.plot(idx, y_test.iloc[:168], label="Actual Demand", color="black", lw=1.8)
    ax.plot(idx, pred_A[:168], label="Linear Regression [Real forecast: 349.6 RMSE]", color=TEAL, ls="--")
    ax.plot(idx, pred_B[:168], label="XGBoost [Perfect weather: 236.2 RMSE]", color=ORANGE, alpha=0.85)
    ticks = pd.date_range(idx[0].normalize(), idx[-1], freq="12h")
    ax.set_xticks(ticks)
    ax.set_xticklabels([t.strftime("%a %d\n%H:%M") for t in ticks], fontsize=7)
    ax.set_title("7-Day Test Forecast: Actual vs. Predictions")
    ax.set_ylabel("Rented Bikes / Hour")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
    _save(fig, path)


LABELS = {
    "Rented Bike Count": "Demand",
    "Temperature(°C)": "Temperature",
    "Dew point temperature(°C)": "Dew point",
    "Humidity(%)": "Humidity",
    "Rainfall(mm)": "Rainfall",
    "Solar Radiation (MJ/m2)": "Solar radiation",
    "Wind speed (m/s)": "Wind speed",
    "Visibility (10m)": "Visibility",
    "Snowfall (cm)": "Snowfall",
}


def clean_label(name):
    """Short, readable feature name, for example 'Humidity (lag 168h)'."""
    base, _, lag = name.partition("_lag_")
    base = LABELS.get(base, base)
    return f"{base} (lag {lag}h)" if lag else base


def plot_importance(imp_A, imp_B, path):
    """Top permutation importances for both setups."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for ax, imp, color, title in [
        (axes[0], imp_A, TEAL, "Real forecast / Linear Regression"),
        (axes[1], imp_B, ORANGE, "Perfect weather / XGBoost"),
    ]:
        shown = imp.sort_values().rename(index=clean_label)
        shown.plot(kind="barh", ax=ax, color=color, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("RMSE Increase (Bikes)")
    _save(fig, path)


def plot_hourly(weekday_mean, weekend_mean, weekday_rmse, weekend_rmse, path):
    """Mean rentals (top row) and test RMSE (bottom row) by hour, weekday vs weekend."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.6), sharex=True, sharey="row")
    colors, styles = ["black", GRAY, TEAL, ORANGE], ["-o", ":", "--", "-"]
    weekday_mean.plot(ax=axes[0, 0], color=colors, style=styles, lw=1.8, markersize=3.5)
    weekend_mean.plot(ax=axes[0, 1], color=colors, style=styles, lw=1.8, markersize=3.5, legend=False)
    weekday_rmse.plot(ax=axes[1, 0], color=colors[1:], style=styles[1:], lw=1.8, legend=False)
    weekend_rmse.plot(ax=axes[1, 1], color=colors[1:], style=styles[1:], lw=1.8, legend=False)
    axes[0, 0].set_title("Weekday (Mon–Fri)")
    axes[0, 1].set_title("Weekend (Sat–Sun)")
    axes[0, 0].set_ylabel("Mean Rentals / Hr")
    axes[1, 0].set_ylabel("Test RMSE (Bikes / Hr)")
    axes[1, 0].set_xlabel("Hour of the Day (0–23)")
    axes[1, 1].set_xlabel("Hour of the Day (0–23)")
    axes[0, 0].set_xticks(range(0, 24, 2))
    _save(fig, path)


def plot_weather_rmse(by_rain, by_temp, by_humidity, path):
    """Test RMSE in dry/rainy hours and across temperature and humidity thirds."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    colors = [GRAY, TEAL, ORANGE]
    for ax, data, title in zip(axes, [by_rain, by_temp, by_humidity],
                               ["Dry vs. Rain", "By Temperature", "By Humidity"]):
        data.plot(kind="bar", ax=ax, color=colors, alpha=0.85, rot=0, legend=False)
        ax.set_title(title)
        ax.set_xlabel("")
    axes[0].set_ylabel("Test RMSE (Bikes / Hr)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    _save(fig, path)


def plot_residual_checks(acf_A, acf_B, res_A, res_B, path):
    """Error autocorrelation (left) and error distribution (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.3))
    lags = range(len(acf_A))
    axes[0].plot(lags, acf_A, color=TEAL, lw=2, label="Linear Regression [Real forecast: 349.6 RMSE]")
    axes[0].plot(lags, acf_B, color=ORANGE, lw=2, label="XGBoost [Perfect weather: 236.2 RMSE]")
    axes[0].axhline(0, color="black", ls="--")
    axes[0].set(title="Residual Autocorrelation", xlabel="Lag (Hours)", ylabel="Autocorrelation")
    axes[0].set_xticks(range(0, 49, 12))
    axes[0].legend(frameon=False, fontsize=9.5)

    axes[1].hist(res_A.dropna(), bins=40, color=TEAL, density=True, alpha=0.45,
                 label=f"Real forecast (mean {res_A.mean():.1f}, SD {res_A.std():.1f})")
    axes[1].hist(res_B.dropna(), bins=40, color=ORANGE, density=True, alpha=0.55,
                 label=f"Perfect weather (mean {res_B.mean():.1f}, SD {res_B.std():.1f})")
    axes[1].axvline(0, color="black", ls="--")
    axes[1].set(title="Test Residual Distribution", xlabel="Error: Actual − Predicted", ylabel="Density")
    axes[1].legend(frameon=False, loc="upper left", fontsize=9.5)
    _save(fig, path)
