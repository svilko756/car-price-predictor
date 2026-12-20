# Used Car Price Prediction: AutoScout24 Germany

An end-to-end machine learning project that estimates the asking price of a used car from a
handful of attributes (make, model, year, mileage, power, fuel, gearbox, listing type).
It covers data cleaning, feature engineering, a leakage-safe training pipeline, model
explainability with SHAP, and an interactive Streamlit app.

**Tech stack:** Python · Pandas · Scikit-learn · XGBoost · SHAP · Matplotlib · Streamlit · Pytest

![Streamlit app](images/app_screenshot.jpg)

## Overview

Buyers, sellers and dealers all face the same question: *what is this car actually worth?*
Asking prices on marketplaces vary widely, and a single number such as "a 2017 Golf"
hides large differences in mileage, power and equipment.

This project learns those price patterns from **46,405 listings on AutoScout24**, one of
Europe's largest online car marketplaces, for the **German market** (registrations 2011 to
2021, collected in 2021). The final XGBoost model predicts a car's asking price with a
**median error of 8.4%** on cars it has never seen, and a Streamlit app makes it usable
by anyone.

## Key results

Both models were trained on the same 80% split (35,167 cars) and evaluated once on the
held-out 20% (8,792 cars). Errors are in euros, on the original price scale.

| Model | MAE (€) | RMSE (€) | R² | Median abs. error | 5-fold CV MAE (€) |
|---|---:|---:|---:|---:|---:|
| Ridge regression (baseline) | 2,413 | 5,067 | 0.884 | 11.1% | 2,405 ± 32 |
| **XGBoost** (monotonic) | **1,731** | **3,783** | **0.936** | **8.4%** | **1,809 ± 37** |

- XGBoost cuts the average error by **28%** compared with the linear baseline.
- Cross-validation on the training set and the test score agree closely, so the model is
  not overfitting.
- Error grows with price but stays roughly proportional to it: XGBoost's MAE is €810 for
  cars under €10k, €1,633 for €10k–30k and €5,788 above €30k.
- **Monotonic constraints:** the model is constrained so the predicted price can never
  rise when a car gets older or its mileage goes up. Without them, the price wobbled the
  wrong way between neighbouring years or mileages, which looks broken in an app. This
  costs about 4% of cross-validated MAE (€1,739 → €1,809). Also constraining horsepower
  would have cost 12%, so it is left free.

## Data cleaning and feature engineering

**Cleaning** (`src/cleaning.py`) keeps **43,959 of 46,405 rows (94.7%)**. Every rule uses
fixed, documented thresholds:

| Rule | Rows removed |
|---|---:|
| Exact duplicate listings | 2,140 |
| Out of scope: trailers, caravans, quadricycles (e.g. Renault Twizy), brand-new cars | 92 |
| Price outside €1,000–€200,000 (placeholders and a few dozen hypercars) | 48 |
| Mileage above 500,000 km (placeholders such as 999,999) | 10 |
| More than 60,000 km per year of age | 117 |
| Sold as "Used", 3+ years old, under 1,000 km (entry errors) | 39 |

Impossible values that don't invalidate the whole listing (for example a Megane with 1 hp)
are set to missing instead of dropping the row.

**Preventing data leakage**

- The cleaning rules never compute statistics over the data, so running them before the
  split cannot leak test information.
- Missing horsepower, fuel and gearbox values are filled **after** the split, inside the
  pipeline, using medians and most common values per make and model **learned from the
  training set only**.
- High-cardinality categories (make, make + model) use scikit-learn's `TargetEncoder`,
  which is cross-fitted, so no car's own price feeds its encoding.
- Duplicates are removed before splitting, so the same listing can't appear in both train
  and test.
- The best model is chosen by cross-validation on the training set; the test set is used
  exactly once.

**Engineered features** (`src/features.py`)

| Feature | Definition | Why it helps |
|---|---|---|
| `car_age` | 2021 (the scrape year) − registration year | Depreciation; measured against the scrape year so it doesn't drift with today's date |
| `km_per_year` | mileage / max(age, 1) | Separates lightly used cars from high-mileage fleet cars (Ridge only: it mixes age and mileage, so it would break XGBoost's monotonic constraints) |
| `log_mileage`, `log_hp` | log transforms | Make the relationships closer to linear for the Ridge baseline |
| `brand_tier` | budget / mainstream / premium / luxury | Fixed market-positioning table, not derived from prices |
| `is_electrified` | electric or hybrid | EV and hybrid price premium |
| `is_nearly_new` | pre-registered, demonstration or employee car | Nearly new cars price close to list price |
| `make_model` | "Volkswagen \| Golf" | A model name alone is ambiguous across makes |

The target is `log(price)`: price is very right-skewed (skewness 12.5, versus 0.6 after the
log transform), and pricing errors are relative. Predictions are converted back to euros
before scoring.

## Model explainability

![SHAP summary](images/shap_summary.png)

![Actual vs. predicted](images/actual_vs_predicted.png)

What the model learned (what-if estimates from the trained model, holding everything else
constant; these are associations in the listings, not causal effects):

- **Age and power drive the price.** Car age and horsepower are the two strongest features
  (each shifts the prediction by about ±25% on average), ahead of the specific make and
  model (±16%) and mileage (±15%).
- **One year of age costs about as much as 22,000 km.** Across 2,000 test cars, one extra
  year at the same mileage lowers the predicted price by a median **6.8%**, and an extra
  10,000 km at the same age by **3.1%**. A typical 2017 VW Golf (116 hp, 12,000 km per year)
  goes from about €20,600 as a 2021 car to about €6,900 as a 2011 car.
- **An automatic gearbox adds about 11%.** Switching the same car from manual to automatic
  raises the predicted price by a median **11.3%**. Fuel type and brand tier add little on
  top of that, because the make + model encoding already captures most of their effect.

## Project structure

```
car-statistics/
├── app.py                     # Streamlit app
├── src/
│   ├── config.py              # paths, reference year, random seed
│   ├── cleaning.py            # stateless cleaning rules + report
│   ├── features.py            # features, GroupImputer, preprocessing pipeline
│   └── train.py               # split, Ridge vs. XGBoost, metrics, SHAP, saving
├── tests/                     # pytest: cleaning, features, backend, app (145 tests)
├── data/
│   ├── raw/                   # autoscout24.csv goes here (not tracked)
│   └── processed/             # cleaned CSV, generated (not tracked)
├── models/
│   ├── xgb_car_price_pipeline.joblib   # trained pipeline (2.3 MB)
│   └── metadata.json          # make/model lists and defaults for the app
├── reports/                   # cleaning_report.json, metrics.json
├── images/                    # plots and app screenshot
├── requirements.txt           # pinned dependencies
└── pyproject.toml             # pytest configuration
```

## How to run locally

Requires **Python 3.12 or newer** (developed and tested on 3.14.7). On macOS, XGBoost also
needs the OpenMP runtime: `brew install libomp`.

1. Create a virtual environment and install the pinned dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Launch the app. The trained model is included in the repository, so this works right away:

   ```bash
   streamlit run app.py
   ```

   It opens at http://localhost:8501.

3. To retrain from scratch, download the dataset (`autoscout24-germany-dataset.csv`, 46,405
   rows, 9 columns) from **[ADD SOURCE LINK]**, save it as `data/raw/autoscout24.csv`, then:

   ```bash
   python -m src.cleaning
   python -m src.train
   ```

   Training takes under a minute and overwrites the model, plots and metrics.

4. Run the tests:

   ```bash
   pytest
   ```

   Tests that need the raw data or the cleaned CSV are skipped automatically if those files
   are missing.

## Limitations and next steps

- Asking prices from 2021 German listings, not final sale prices, and not adjusted for
  today's market.
- No information on trim level, condition, options, colour or accident history, which
  explains much of the remaining error.
- Cars above €200,000 and quadricycles are out of scope.
- Possible next steps: hyperparameter search, quantile regression for calibrated price
  ranges, per-prediction SHAP explanations in the app, and deployment to Streamlit
  Community Cloud.
