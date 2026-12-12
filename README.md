# Seoul Bike Sharing Demand: 24-hour forecast

🔗 **[Live Demo →](https://seoul-bike-demand-forecast.streamlit.app/)**

Forecast hourly bike rentals in Seoul for the next 24 hours, using only information that is
available at midnight. Based on the MA7442 Modelling Data group project (University of Leicester),
with the code moved from a notebook into a small Python package with tests and an app.

## Question

1. How accurate is a day-ahead forecast compared with a seasonal naive baseline?
2. Which features does the model rely on most?
3. When and where are the forecast errors largest?

## Method

- Hourly index. Closed hours (Functioning Day = No) are set to missing and are not forward-filled.
- Lags are built on the full hourly timeline, so a lag never jumps over a closure.
- Chronological 80/20 split. Test period: 31 Aug to 30 Nov 2018 (1,562 scored hours).
- Models: Linear Regression, Random Forest, XGBoost. Tuned with 5-fold TimeSeriesSplit on the training set.
- Models are chosen by cross-validated RMSE. The test set is only reported.
- `Seasons` is dropped, because autumn appears only in the test period.

## Results (test set)

| Setup | Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Baseline | Seasonal naive (24h) | 436.30 | 252.39 | 0.50 |
| Real forecast | Linear Regression | 349.55 | 229.09 | 0.68 |
| Perfect weather | XGBoost (tuned) | 236.25 | 159.79 | 0.85 |

![First Test Week Forecast vs Actual](reports/figures/first_test_week.png)

- Real forecast RMSE is 19.9% below the baseline. Perfect weather is 45.9% below.
- Permutation importance: past demand (lag_24, lag_168) is the top feature in both setups.
  With observed weather, humidity and temperature come next.
- Errors are largest at weekday rush hours (08:00 and 18:00) and in rain. Real forecast RMSE rises
  from 317 (dry) to 811 (rainy). Perfect weather rises from 234 to 277.
- All results show association, not cause. Only one year of data is used.

Figures are in `reports/figures/`. The full results table is in `reports/model_results.csv`.

## Project structure

```text
main.py               # run the full pipeline
src/data.py           # load CSV, mask closed hours
src/features.py       # calendar features, lags, split, feature sets
src/models.py         # baselines, tuning, results table
src/evaluate.py       # error by hour and weather, residuals, permutation importance
src/plots.py          # all figures (saved with savefig)
app/streamlit_app.py  # app to compare forecasts on a test day
tests/                # pytest checks (no forward-fill, lags, split, feature sets)
notebooks/            # original notebook
```

## Run it

```bash
pip install -r requirements.txt
python main.py
python -m pytest
streamlit run app/streamlit_app.py
```

---

## 📚 References

* Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5–32. Available at: https://doi.org10.1023/A:1010933404324.
* Easwaramoorthy, S. (2020) *Seoul Bike Sharing Demand* [Dataset], UCI Machine Learning Repository. Available at: https://doi.org10.24432/C5F62R (Accessed: 8 December 2026).
* Eren, E. and Uz, V.E. (2020) 'A review on bike-sharing: The factors affecting bike-sharing demand', *Sustainable Cities and Society*, 54, 101882.
* Sathishkumar, V.E., Park, J. and Cho, Y. (2020) 'Using data mining techniques for bike sharing demand prediction in metropolitan city', *Computer Communications*, 153, pp. 353–366. Available at: https://doi.org10.1016/j.comcom.2020.02.007.

**Dataset License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## 👥 Team

**MA7442 Modelling Data — Group PG7 (University of Leicester)**  
- **Arijit Guchhait**
- **Bodeddula Vinay Babu**
- **Mora Sivani**
- **Rallapalli Anish**
- **Surneeda Aryan Rajesh**
