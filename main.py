"""Run the full Seoul Bike demand pipeline: data, features, models, tables and figures."""

from pathlib import Path

import pandas as pd

from src.data import load_hourly
from src.evaluate import (
    adf_p_value, mean_by_hour, residual_acf, residuals, rmse_by_hour, rmse_by_rain,
    rmse_by_tercile, squared_errors, summary_stats, top_permutation_importance,
)
from src.features import (
    add_calendar_features, add_lag_features, make_xy, perfect_weather_columns,
    real_forecast_columns, split_chronological,
)
from src.models import baseline_table, compare_models
from src.plots import (
    plot_first_week, plot_hourly, plot_importance, plot_residual_checks, plot_weather_rmse,
)

DATA_PATH = Path("data/SeoulBikeData.csv")
REPORTS = Path("reports")
FIGURES = REPORTS / "figures"

SETUP_A = "A: Real forecast"
SETUP_B = "B: Perfect weather"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Data and features
    df = add_lag_features(add_calendar_features(load_hourly(DATA_PATH)))
    X, y = make_xy(df)
    X_train, X_test, y_train, y_test = split_chronological(X, y)
    XA_train, XA_test = real_forecast_columns(X_train), real_forecast_columns(X_test)
    XB_train, XB_test = perfect_weather_columns(X_train), perfect_weather_columns(X_test)

    # 2. Models: baselines, tuning, results table
    scenarios = {SETUP_A: (XA_train, XA_test), SETUP_B: (XB_train, XB_test)}
    table, best = compare_models(scenarios, y_train, y_test)
    columns = ["Setup", "Model Name", "CV RMSE", "CV-Train Gap", "Test RMSE", "Test MAE", "Test R²"]
    results = pd.concat([baseline_table(X_test, y_test), table])[columns]
    results.round(2).to_csv(REPORTS / "model_results.csv", index=False)
    print(results.round(2).to_string(index=False))

    # 3. Selected models (chosen by CV RMSE) and predictions
    model_A = best[(SETUP_A, "Linear Regression")]
    model_B = best[(SETUP_B, "XGBoost(Tuned)")]
    pred_A, pred_B = model_A.predict(XA_test), model_B.predict(XB_test)
    naive = X_test["Rented Bike Count_lag_24"]
    predictions = pd.DataFrame(
        {"Actual": y_test, "Seasonal Naive (24h)": naive,
         "Real forecast (Linear)": pred_A, "Perfect weather (XGBoost)": pred_B},
        index=y_test.index,
    )
    predictions.round(1).to_csv(REPORTS / "test_predictions.csv")

    # 4. RQ1 and RQ2 figures
    plot_first_week(y_test, pred_A, pred_B, FIGURES / "first_test_week.png")
    imp_A = top_permutation_importance(model_A, XA_test, y_test)
    imp_B = top_permutation_importance(model_B, XB_test, y_test)
    plot_importance(imp_A, imp_B, FIGURES / "permutation_importance.png")

    # 5. RQ3: error by hour and by weather
    names = {"Seasonal Naïve (24h lag)": naive, "Real forecast (Linear)": pred_A,
             "Perfect weather (XGBoost)": pred_B}
    errors = squared_errors(y_test, names)
    mean_df = pd.DataFrame({"Actual": y_test, **names}, index=y_test.index)
    plot_hourly(
        mean_by_hour(mean_df, False), mean_by_hour(mean_df, True),
        rmse_by_hour(errors, False), rmse_by_hour(errors, True),
        FIGURES / "error_by_hour.png",
    )
    by_rain = rmse_by_rain(errors, X_test)
    by_temp = rmse_by_tercile(errors, X_test, "Temperature(°C)", ["Cool", "Mild", "Warm"])
    by_humidity = rmse_by_tercile(errors, X_test, "Humidity(%)", ["Low", "Moderate", "High"])
    plot_weather_rmse(by_rain, by_temp, by_humidity, FIGURES / "error_by_weather.png")

    # 6. Model checks
    res_A, res_B = residuals(y_test, pred_A), residuals(y_test, pred_B)
    acf_A, acf_B = residual_acf(res_A), residual_acf(res_B)
    plot_residual_checks(acf_A, acf_B, res_A, res_B, FIGURES / "residual_checks.png")

    print("\nADF p-value (y_train):", adf_p_value(y_train))
    print("Error mean / SD (Real, Perfect):", summary_stats(res_A), summary_stats(res_B))
    print("Lag-1 ACF (Real, Perfect):", round(acf_A[1], 2), round(acf_B[1], 2))
    print("Rain RMSE:\n", by_rain.round(0))


if __name__ == "__main__":
    main()
