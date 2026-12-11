"""Baselines, tuning with time-ordered cross-validation, and the model table."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

SEED = 42

# Random Forest: 4 * 3 * 2 = 24 settings
PARAM_GRID_RF = {
    "max_depth": [5, 8, 12, 20],
    "min_samples_leaf": [1, 10, 30],
    "max_features": [0.8, 1.0],
}

# XGBoost: 4 * 3 * 2 * 2 * 2 = 96 settings
PARAM_GRID_XGB = {
    "max_depth": [1, 2, 3, 5],
    "learning_rate": [0.05, 0.1, 0.2],
    "n_estimators": [100, 300],
    "subsample": [0.8, 1.0],
    "reg_lambda": [1.0, 5.0],
}

MODEL_NAMES = ["Linear Regression", "Random Forest(Tuned)", "XGBoost(Tuned)"]


def get_model(name):
    """Return a fresh, untuned model by name."""
    if name == "Linear Regression":
        return LinearRegression(n_jobs=-1)
    if name == "Random Forest(Tuned)":
        return RandomForestRegressor(random_state=SEED, criterion="squared_error")
    return XGBRegressor(random_state=SEED, objective="reg:squarederror")


def get_param_grid(name):
    """Tuning grid by model name. Linear Regression has nothing to tune."""
    if name == "Random Forest(Tuned)":
        return PARAM_GRID_RF
    if name == "XGBoost(Tuned)":
        return PARAM_GRID_XGB
    return {}


def score(y_true, y_pred):
    """RMSE, MAE and R2 for one set of predictions."""
    return {
        "Test RMSE": root_mean_squared_error(y_true, y_pred),
        "Test R²": r2_score(y_true, y_pred),
        "Test MAE": mean_absolute_error(y_true, y_pred),
    }


def baseline_table(X_test, y_test):
    """Seasonal naive baselines: same hour yesterday and same hour last week."""
    rows = []
    for lag, label in [(24, "Seasonal Naïve (24h)"), (168, "Seasonal Naïve (168h)")]:
        pred = X_test[f"Rented Bike Count_lag_{lag}"]
        rows.append({"Setup": "0: Baseline", "Model Name": label, **score(y_test, pred)})
    return pd.DataFrame(rows)


def tune_model(name, X_train, y_train, n_splits=5):
    """Grid search scored by CV RMSE. Each validation fold is after its training data."""
    return GridSearchCV(
        get_model(name),
        param_grid=get_param_grid(name),
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    ).fit(X_train, y_train)


def model_row(setup, name, grid, X_train, y_train, X_test, y_test):
    """One row of the results table for a tuned model."""
    cv_rmse = -grid.best_score_
    train_rmse = root_mean_squared_error(y_train, grid.predict(X_train))
    return {
        "Setup": setup,
        "Model Name": name,
        "CV RMSE": cv_rmse,
        "CV-Train Gap": cv_rmse - train_rmse,
        **score(y_test, grid.predict(X_test)),
    }


def compare_models(scenarios, y_train, y_test):
    """Tune every model in every setup. Returns (results table, best models by key).

    scenarios: {"A: Real forecast": (X_train_A, X_test_A), ...}
    """
    rows, best = [], {}
    for setup, (X_tr, X_te) in scenarios.items():
        for name in MODEL_NAMES:
            grid = tune_model(name, X_tr, y_train)
            best[(setup, name)] = grid.best_estimator_
            rows.append(model_row(setup, name, grid, X_tr, y_train, X_te, y_test))
    table = pd.DataFrame(rows).sort_values(["Setup", "CV RMSE", "Test RMSE"])
    return table, best
