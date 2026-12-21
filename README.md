# Used Car Price Prediction: Bulgaria 2026

An end-to-end machine learning project that estimates the asking price of a used car in
Bulgaria from a handful of attributes (make, model, year, mileage, power, fuel, gearbox).
It covers polite web scraping, data cleaning, feature engineering, a leakage-safe training
pipeline, model explainability with SHAP, and an interactive Streamlit app.

**Tech stack:** Python · Requests · Beautiful Soup · Pandas · Scikit-learn · XGBoost · SHAP ·
Matplotlib · Streamlit · Pytest

![Streamlit app](images/app_screenshot.jpg)

## Overview

Buyers, sellers and dealers all face the same question: *what is this car actually worth?*
Asking prices on marketplaces vary widely, and a single number such as "a 2018 Golf"
hides large differences in mileage, power and equipment.

This project learns those price patterns from **4,197 used-car listings scraped from
mobile.bg**, Bulgaria's largest car marketplace, in **December 2026** (registrations 2000 to
2026 after cleaning). The final XGBoost model predicts a car's asking price with a **median
error of 17.9%** on cars it has never seen, and a Streamlit app makes it usable by anyone.
Under the estimate, the app shows a real photo of the selected car, found with a
DuckDuckGo image search for its year, make and model (free, no API key). The search and
download run in the background, so the price and the rest of the page never wait; a
plain panel holds the photo's place until it arrives. Each car is looked up once a day
at most; if no photo is found, none is shown. A "Recent estimates" table below keeps the
last 10 cars estimated in the session, newest first, for side-by-side comparison, with
a "Clear History" button.

## Key results

Both models were trained on the same 80% split (3,165 cars) and evaluated once on the
held-out 20% (792 cars). Errors are in euros, on the original price scale.

| Model | MAE (€) | RMSE (€) | R² | Median abs. error | 5-fold CV MAE (€) |
|---|---:|---:|---:|---:|---:|
| Ridge regression (baseline) | 4,404 | 9,415 | 0.758 | 18.1% | 4,419 ± 214 |
| **XGBoost** (monotonic) | **4,313** | **9,524** | 0.752 | **17.9%** | **4,082 ± 278** |

- XGBoost was selected by 5-fold cross-validated MAE, where it beats the linear baseline by
  **8%** (€4,082 vs €4,419). On the single test split the two are close: XGBoost has the
  lower MAE and median error, Ridge a slightly better RMSE and R².
- Error grows with price but stays roughly proportional to it: XGBoost's MAE is €1,195 for
  cars under €10k, €3,996 for €10k–30k and €12,761 above €30k.
- **Monotonic constraints:** the model is constrained so the predicted price can never
  rise when a car gets older or its mileage goes up, and never fall when horsepower goes
  up. Without them, the price wobbles the wrong way between neighbouring values (for
  example, a 150 hp Opel Corsa priced below a 60 hp one), which looks broken in an app.
  This costs about 6% of cross-validated MAE (€3,846 → €4,082), a trade-off chosen for
  predictions that always move in the expected direction.
- With about 3,200 training cars, the data set is small: errors are larger than for
  markets with tens of thousands of listings, and the main lever for accuracy is more data.

## Data collection

`src/scraper.py` collects listings from mobile.bg's public search results (one request per
20 listings; individual ad pages are never opened):

- **Used cars only**, newest listings first.
- mobile.bg shows at most 150 pages per search, so the scraper runs **one search per price
  bracket** (under €3k, €3–6k, €6–10k, €10–15k, €15–22k, €22–35k, over €35k) and takes 30
  pages from each. Every price range is equally represented, which suits a price model;
  the counts are therefore not market shares.
- **Polite and robust:** a random 1.5–3 s pause between requests, a timeout with one retry
  and backoff, a stop on any block page, checkpoints every 10 pages and `--resume`.
- **Privacy:** only car attributes and the ad URL are stored; no seller names, phone numbers
  or ad descriptions.

## Data cleaning and feature engineering

**Cleaning** (`src/cleaning.py`) keeps **3,957 of 4,197 rows (94.3%)**. Every rule uses
fixed, documented thresholds:

| Rule | Rows removed |
|---|---:|
| Exact duplicate listings | 10 |
| Out of scope: no identifiable make, quadricycles | 1 |
| Price missing or outside €500–€200,000 | 49 |
| Registration year outside 2000–2026 | 105 |
| Mileage above 500,000 km (placeholders such as 9,999,999) | 23 |
| More than 60,000 km per year of age | 38 |
| 3+ years old with under 1,000 km (entry errors) | 14 |

Make spellings are standardised (for example "VW" → "Volkswagen"), and any price still
quoted in leva is converted at the fixed rate of 1.95583 BGN per euro (none were in this
scrape). Impossible values that don't invalidate the whole listing (for example an
implausible horsepower) are set to missing instead of dropping the row.

**Preventing data leakage**

- The cleaning rules never compute statistics over the data, so running them before the
  split cannot leak test information.
- Missing horsepower, fuel and gearbox values (horsepower is missing for 9% of cars) are
  filled **after** the split, inside the pipeline, using medians and most common values
  per make and model **learned from the training set only**.
- High-cardinality categories (71 makes, 688 make + model pairs) use scikit-learn's
  `TargetEncoder`, which is cross-fitted, so no car's own price feeds its encoding.
- Duplicates are removed before splitting, so the same listing can't appear in both train
  and test.
- The best model is chosen by cross-validation on the training set; the test set is used
  exactly once.

**Engineered features** (`src/features.py`)

| Feature | Definition | Why it helps |
|---|---|---|
| `car_age` | 2026 (the scrape year) − registration year | Depreciation; measured against the scrape year so it doesn't drift with today's date |
| `km_per_year` | mileage / max(age, 1) | Separates lightly used cars from high-mileage ones (Ridge only: it mixes age and mileage, so it would break XGBoost's monotonic constraints) |
| `log_mileage`, `log_hp` | log transforms | Make the relationships closer to linear for the Ridge baseline |
| `brand_tier` | budget / mainstream / premium / luxury | Fixed market-positioning table, not derived from prices |
| `is_electrified` | electric, hybrid or plug-in hybrid | EV and hybrid price premium |
| `make_model` | "Volkswagen \| Golf" | A model name alone is ambiguous across makes |

The target is `log(price)`: price is right-skewed (skewness 2.7, versus −0.2 after the log
transform), and pricing errors are relative. Predictions are converted back to euros
before scoring.

## Model explainability

![SHAP summary](images/shap_summary.png)

![Actual vs. predicted](images/actual_vs_predicted.png)

What the model learned (what-if estimates from the trained model on the 792 test cars,
holding everything else constant; these are associations in the listings, not causal
effects):

- **Age drives the price.** Car age is by far the strongest feature (it shifts the
  prediction by about ±69% on average), followed by horsepower (±37%), mileage (±13%) and
  the specific make and model (±10%).
- **One year of age costs about 7%.** One extra year at the same mileage lowers the
  predicted price by a median **7.1%**, while an extra 10,000 km at the same age lowers it
  by only **1.0%**. In these listings, mileage adds little once age is known; one possible
  reason is that stated mileage on older imported cars is often not trusted by buyers.
  A VW Golf diesel (115 hp, 15,000 km per year) goes from about €19,100 as a 2026 car to
  about €8,800 as a 2018 car and €3,500 as a 2010 car.
- **An automatic gearbox adds about 12%.** Switching the same car from manual to automatic
  raises the predicted price by a median **11.6%**. Fuel type and brand tier add little on
  top of that, because the make + model encoding already captures most of their effect.

## Project structure

```
car-statistics/
├── app.py                     # Streamlit app
├── src/
│   ├── config.py              # paths, reference year (2026), random seed
│   ├── scraper.py             # polite mobile.bg scraper (search result cards only)
│   ├── cleaning.py            # stateless cleaning rules + report
│   ├── features.py            # features, GroupImputer, preprocessing pipeline
│   ├── images.py              # real car photo via DuckDuckGo image search
│   ├── photo_loader.py        # finds photos in the background, keeps them for a day
│   └── train.py               # split, Ridge vs. XGBoost, metrics, SHAP, saving
├── tests/                     # pytest: scraper, cleaning, features, backend, app, images, photo loader
├── data/
│   ├── raw/                   # bulgaria_cars.csv from the scraper (not tracked)
│   └── processed/             # cleaned CSV, generated (not tracked)
├── models/
│   ├── xgb_car_price_pipeline.joblib   # trained pipeline (0.5 MB)
│   └── metadata.json          # make/model lists, defaults and input bounds for the app
├── reports/                   # cleaning_report.json, metrics.json
├── images/                    # plots and app screenshot
├── requirements.txt           # pinned app dependencies (what Streamlit Cloud installs)
├── requirements-dev.txt       # + scraping, training and tests
└── pyproject.toml             # pytest configuration
```

## How to run locally

Requires **Python 3.12 or newer** (developed and tested on 3.14.7). On macOS, XGBoost also
needs the OpenMP runtime: `brew install libomp`.

1. Clone the repository and go into it:

   ```bash
   git clone https://github.com/svilko756/car-price-predictor.git
   cd car-price-predictor
   ```

2. Create a virtual environment and install the pinned dependencies. `requirements-dev.txt`
   adds what scraping, training and the tests need; `requirements.txt` alone runs the app:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-dev.txt
   ```

   On Windows, use `python -m venv .venv` and `.venv\Scripts\activate` instead.

3. Launch the app. The trained model is included in the repository, so this works right away:

   ```bash
   streamlit run app.py
   ```

   It opens at http://localhost:8501.

4. To rebuild everything from fresh data, scrape the listings (about 10 minutes, 210 polite
   requests), then clean and train:

   ```bash
   python -m src.scraper
   python -m src.cleaning
   python -m src.train
   ```

   The scraper writes `data/raw/bulgaria_cars.csv`; add `--resume` to continue an
   interrupted run. Training takes under a minute and overwrites the model, plots and
   metrics. A new scrape gives different listings, so the numbers above will change.

5. Run the tests with `pytest -v`. Two tests need the scraped
   CSV files, which are not in the repository, so they are skipped after a fresh clone.

## Deploying to Streamlit Community Cloud

The trained model, its metadata and the plots are in the repository, so the app needs no
data files or training step. Create the app from this repository with `app.py` as the main
file, and under **Advanced settings** pick Python 3.12 or newer (3.14 matches development).
Community Cloud installs `requirements.txt`, which holds only what the app needs. The
scikit-learn and XGBoost pins must stay at the versions the model was saved with.

The car photo comes from DuckDuckGo. If its search is rate-limited on the shared cloud
network, the app shows the estimate without a photo and tries again a minute later.

4. Run the tests:

   ```bash
   pytest
   ```

   Tests that need the raw data or the cleaned CSV are skipped automatically if those files
   are missing. The scraper tests never touch the network.

## Limitations and next steps

- Asking prices from December 2026 Bulgarian listings, not final sale prices.
- A small data set (about 4,000 listings), sampled evenly across price brackets.
- No information on trim level, condition, options, colour, import history or accident
  history, which explains much of the remaining error.
- Cars registered before 2000, cars above €200,000 and quadricycles are out of scope.
- The car photo is the top web image result for the car's year, make and model, so it
  can show a different trim, colour or body style.
- Possible next steps: scrape more pages per bracket, hyperparameter search, quantile
  regression for calibrated price ranges, per-prediction SHAP explanations in the app, and
  deployment to Streamlit Community Cloud.
