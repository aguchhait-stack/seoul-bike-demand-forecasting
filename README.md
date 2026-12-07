# Seoul Bike Sharing Demand Forecasting (MA7442 Assessment 3)

**Group PG7**

Predictive modeling and error analysis of hourly public bicycle demand in Seoul, South Korea, built in a Jupyter Notebook and rendered as a Quarto Revealjs presentation.

## Overview
- **Goal:** Forecast hourly bike rentals 24 hours ahead to support overnight fleet rebalancing, identify temporal and weather demand drivers, and diagnose model error patterns.
- **Dataset:** [UCI Machine Learning Repository – Seoul Bike Sharing Demand](https://uci.edu) (`data/SeoulBikeData.csv`, 8,760 hourly observations from Dec 2017 – Nov 2018, CC BY 4.0).
- **Modeling Setups:**
  - **Setup A (Real Forecast):** Uses historical demand lags (`lag_24`, `lag_168`), lagged weather features, and calendar/temporal features (no same-hour weather leakage).
  - **Setup B (Perfect Weather):** Adds same-hour observed weather conditions to benchmark weather sensitivity.
- **Models Evaluated:** Seasonal Naïve Baseline, Linear Regression, Random Forest, and XGBoost (validated using an 80/20 chronological train-test split and `TimeSeriesSplit`).

## Repository Structure
```text
├── data/
│   └── SeoulBikeData.csv      # Raw dataset
├── custom.css                 # Custom Revealjs slide styling
├── MA7442_A3_PG7.ipynb        # Jupyter Notebook & Quarto Revealjs slides
├── MA7442_A3_PG7.html         # Rendered self-contained presentation
└── README.md
```

## How to Run

### Prerequisites
- Python 3.9+ (`pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`, `statsmodels`, `jupyter`)
- [Quarto CLI](https://quarto.org)

### Render the Presentation
```bash
quarto render MA7442_A3_PG7.ipynb
```
*(Open `MA7442_A3_PG7.html` in a browser and press **S** to view speaker notes.)*
