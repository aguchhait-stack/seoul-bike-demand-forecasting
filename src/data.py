"""Load the Seoul Bike data and build a clean hourly time series."""

import numpy as np
import pandas as pd


def load_raw(path):
    """Read the CSV. The file uses latin-1 encoding and DD/MM/YYYY dates."""
    return pd.read_csv(
        path,
        encoding="latin-1",
        parse_dates=["Date"],
        date_format="%d/%m/%Y",
    )


def mask_closures(bike):
    """Set demand to NaN when the system is closed. No forward-fill."""
    out = bike.copy()
    out.loc[out["Functioning Day"] == "No", "Rented Bike Count"] = np.nan
    return out.drop(columns="Functioning Day")


def set_hourly_index(bike):
    """Use Date + Hour as the index and keep rows in time order."""
    out = bike.copy()
    out.index = bike["Date"] + pd.to_timedelta(bike["Hour"], unit="h")
    out = out.drop(columns=["Hour", "Date"]).sort_index()
    out.index.name = "timestamp"
    return out


def load_hourly(path):
    """Raw CSV to a closure-aware hourly DataFrame."""
    return set_hourly_index(mask_closures(load_raw(path)))
