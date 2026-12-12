"""Small app: pick a test day and compare actual demand with both forecasts."""

from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS = Path(__file__).resolve().parent.parent / "reports"


@st.cache_data
def load_predictions():
    return pd.read_csv(REPORTS / "test_predictions.csv", index_col=0, parse_dates=True)


@st.cache_data
def load_results():
    return pd.read_csv(REPORTS / "model_results.csv")


def day_rmse(day_df, column):
    return float(((day_df["Actual"] - day_df[column]) ** 2).mean() ** 0.5)


def main():
    st.set_page_config(page_title="Seoul Bike Demand", layout="wide")
    st.title("Seoul Bike Sharing: 24-hour demand forecast")
    st.write(
        "Forecasts are for the test period (31 Aug to 30 Nov 2018). "
        "Real forecast uses only information available at midnight. "
        "Perfect weather also uses the observed same-hour weather, so it is a best case."
    )

    preds = load_predictions()
    days = sorted(set(preds.index.date))
    day = st.date_input("Test day", value=days[0], min_value=days[0], max_value=days[-1])
    day_df = preds[preds.index.date == day]

    if day_df.empty:
        st.warning("No scored hours on this day (closed hours are not scored).")
    else:
        show = ["Actual", "Real forecast (Linear)", "Perfect weather (XGBoost)"]
        st.line_chart(day_df[show])
        col1, col2, col3 = st.columns(3)
        col1.metric("Seasonal naive RMSE", f"{day_rmse(day_df, 'Seasonal Naive (24h)'):.0f}")
        col2.metric("Real forecast RMSE", f"{day_rmse(day_df, 'Real forecast (Linear)'):.0f}")
        col3.metric("Perfect weather RMSE", f"{day_rmse(day_df, 'Perfect weather (XGBoost)'):.0f}")

    st.subheader("Model results (test period)")
    st.dataframe(load_results(), hide_index=True)


if __name__ == "__main__":
    main()
