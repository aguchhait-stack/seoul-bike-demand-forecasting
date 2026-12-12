"""App: one tab per research question. Tab 1 is interactive, the others show saved figures."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPORTS = Path(__file__).resolve().parent.parent / "reports"
FIGURES = REPORTS / "figures"

SERIES = ["Actual", "Real forecast (Linear)", "Perfect weather (XGBoost)", "Seasonal Naive (24h)"]
RMSE_COLUMNS = ["Seasonal Naive (24h)", "Real forecast (Linear)", "Perfect weather (XGBoost)"]
COLORS = {
    "Actual": "#e15759",
    "Real forecast (Linear)": "#20a39e",
    "Perfect weather (XGBoost)": "#f5a623",
    "Seasonal Naive (24h)": "#9e9e9e",
}


@st.cache_data
def load_predictions():
    return pd.read_csv(REPORTS / "test_predictions.csv", index_col=0, parse_dates=True)


@st.cache_data
def load_results():
    return pd.read_csv(REPORTS / "model_results.csv")


def filter_predictions(preds, start, end, day_type, hours):
    """Keep rows inside the date range, day type and hour range."""
    out = preds[(preds.index.date >= start) & (preds.index.date <= end)]
    if day_type == "Weekdays":
        out = out[out.index.weekday < 5]
    elif day_type == "Weekends":
        out = out[out.index.weekday >= 5]
    return out[(out.index.hour >= hours[0]) & (out.index.hour <= hours[1])]


def rmse(df, column):
    return float(((df["Actual"] - df[column]) ** 2).mean() ** 0.5)


def show_figure(name, caption):
    """Show a saved figure, or tell the user to run main.py first."""
    path = FIGURES / name
    if path.exists():
        st.image(str(path))
        st.caption(caption)
    else:
        st.info(f"{name} not found. Run `python main.py` first.")


def tab_accuracy():
    st.write("How close is a day-ahead forecast? Filter the test period and compare the RMSE.")
    preds = load_predictions()
    first, last = preds.index.min().date(), preds.index.max().date()
    first_week_end = (preds.index.min() + pd.Timedelta(days=6)).date()

    show = st.pills("Lines to show", SERIES, selection_mode="multi",
                    default=["Actual", "Real forecast (Linear)", "Perfect weather (XGBoost)"])
    day_type = st.segmented_control("Day type", ["All", "Weekdays", "Weekends"], default="All") or "All"
    col1, col2 = st.columns(2)
    picked = col1.date_input("Date range (starts with the first week)", value=(first, first_week_end),
                            min_value=first, max_value=last)
    hours = col2.slider("Hours of the day", 0, 23, (0, 23))
    start, end = (picked[0], picked[-1]) if len(picked) > 0 else (first, last)

    data = filter_predictions(preds, start, end, day_type, hours)
    if data.empty or not show:
        st.warning("Nothing to show. Choose at least one line and a range with scored hours.")
    else:
        plot_df = data[show].rename_axis("Timestamp").reset_index()
        long_df = plot_df.melt("Timestamp", var_name="Series", value_name="Rented Bike Count")
        chart = (
            alt.Chart(long_df)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("Timestamp:T", title="Date & Hour", axis=alt.Axis(format="%a %d %H:%M", tickCount={"interval": "hour", "step": 12}, labelAngle=0)),
                y=alt.Y("Rented Bike Count:Q", title="Rented Bike Count (Bikes/hr)"),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(domain=show, range=[COLORS[name] for name in show]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                strokeDash=alt.condition(
                    alt.datum.Series == "Real forecast (Linear)",
                    alt.value([6, 4]),
                    alt.value([0]),
                ),
                tooltip=["Timestamp:T", "Series:N", alt.Tooltip("Rented Bike Count:Q", format=",.0f")],
            )
            .properties(height=420)
            .interactive()
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption(f"{len(data):,} scored hours shown. Widen the date range to see the full test period.")
        cols = st.columns(3)
        for col, name in zip(cols, RMSE_COLUMNS):
            col.metric(f"RMSE: {name}", f"{rmse(data, name):.0f}")

    st.subheader("Model results (full test period)")
    st.dataframe(load_results(), hide_index=True)


def tab_features():
    st.write("Which features does the model rely on most?")
    show_figure(
        "permutation_importance.png",
        "Rise in test RMSE when one feature is shuffled. It shows reliance, not direction. "
        "Past demand (lag_24 and lag_168) is the top feature in both setups. "
        "With observed weather, humidity and temperature come next.",
    )


def tab_errors():
    st.write("When are the forecast errors largest?")
    show_figure(
        "error_by_hour.png",
        "Top row: mean rentals. Bottom row: test RMSE. Weekday errors are highest around 08:00 and 18:00. "
        "At weekends the highest error is at 16:00.",
    )
    show_figure(
        "error_by_weather.png",
        "Real forecast RMSE rises from 317 in dry hours to 811 in rainy hours. "
        "Perfect weather rises from 234 to 277. Only 60 test hours are rainy, "
        "so this is an indication and not a pure weather effect.",
    )


def tab_checks():
    st.write("Do the errors behave well?")
    show_figure(
        "residual_checks.png",
        "Errors in one hour are linked to the next hour (lag-1 correlation 0.84 for Real forecast "
        "and 0.59 for Perfect weather). The link drops to near zero after about 12 hours, "
        "with no spike at 24 hours. Average errors are +40 and +18 bikes per hour.",
    )


def main():
    st.set_page_config(page_title="Seoul Bike Demand", layout="wide")
    if not (REPORTS / "test_predictions.csv").exists():
        import subprocess, sys
        with st.spinner("Running forecast pipeline for the first time..."):
            subprocess.run([sys.executable, "main.py"], check=True)
    st.title("Seoul Bike Sharing: 24-hour demand forecast")
    st.write(
        "Test period: 31 Aug to 30 Nov 2018. Real forecast uses only information available "
        "at midnight. Perfect weather also uses the observed same-hour weather, so it is a best case."
    )
    t1, t2, t3, t4 = st.tabs(
        ["1. Accuracy (RQ1)", "2. Key features (RQ2)", "3. Errors (RQ3)", "4. Model checks"]
    )
    with t1:
        tab_accuracy()
    with t2:
        tab_features()
    with t3:
        tab_errors()
    with t4:
        tab_checks()


if __name__ == "__main__":
    main()
