"""Error by hour and weather, residuals and permutation importance."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from statsmodels.tsa.stattools import acf, adfuller


def squared_errors(y_test, predictions):
    """Squared error per hour for each named prediction (a dict of name -> array)."""
    return pd.DataFrame(
        {name: (y_test - pred) ** 2 for name, pred in predictions.items()},
        index=y_test.index,
    )


def rmse_by_hour(error_df, weekend):
    """RMSE for each hour of the day, for weekends (True) or weekdays (False)."""
    mask = error_df.index.weekday >= 5 if weekend else error_df.index.weekday < 5
    return error_df[mask].groupby(error_df[mask].index.hour).mean() ** 0.5


def rmse_by_rain(error_df, X_test):
    """RMSE in dry hours (0 mm) and rainy hours (> 0 mm)."""
    groups = X_test["Rainfall(mm)"].map(lambda x: "Rainy" if x > 0 else "Dry")
    return error_df.groupby(groups).mean() ** 0.5


def rmse_by_tercile(error_df, X_test, column, labels):
    """RMSE for the low, middle and high third of one weather column."""
    bins = pd.qcut(X_test[column], q=3, labels=labels)
    return error_df.groupby(bins, observed=False).mean() ** 0.5


def top_permutation_importance(model, X_test, y_test, n=8):
    """Rise in test RMSE when one feature is shuffled. Shows reliance, not direction."""
    result = permutation_importance(
        model, X_test, y_test, scoring="neg_root_mean_squared_error", random_state=42
    )
    return pd.Series(result.importances_mean, X_test.columns).nlargest(n)


def residuals(y_test, pred):
    """Test errors (actual - predicted) on a full hourly index."""
    return (y_test - pred).asfreq("h")


def residual_acf(res, nlags=48):
    """Autocorrelation of the errors. Missing hours are skipped in pairs."""
    return acf(res, nlags=nlags, missing="conservative")


def adf_p_value(series):
    """p-value of the ADF test. A small value means no unit root."""
    return adfuller(series, result_object=False)[1]


def summary_stats(res):
    """Mean and SD of the errors."""
    return {"mean": float(res.mean()), "sd": float(res.std())}


def mean_by_hour(df, weekend):
    """Mean of each column for each hour of the day, weekends (True) or weekdays (False)."""
    mask = df.index.weekday >= 5 if weekend else df.index.weekday < 5
    return df[mask].groupby(df[mask].index.hour).mean()
