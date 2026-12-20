"""Streamlit app: interactive used-car price predictor.

Run from the project root:
    .venv/bin/streamlit run app.py

How train/serving skew is prevented
-----------------------------------
The saved pipeline contains every preprocessing step used in training: the group
imputer, ``src.features.add_features`` (via FeatureBuilder), the encoders and the
model. The app therefore sends ``pipeline.predict`` exactly the raw columns training
used (``INPUT_FEATURES``, same dtypes), and the pipeline runs the identical feature
code. Calling ``add_features`` before ``predict`` would build features twice, so the
app calls it separately only to display the engineered values.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.cleaning import MAX_KM_PER_YEAR, MAX_MILEAGE, MIN_PLAUSIBLE_HP, UNKNOWN_MODEL
from src.config import (
    ACTUAL_VS_PREDICTED_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    REFERENCE_YEAR,
    SHAP_SUMMARY_PATH,
)
from src.features import INPUT_FEATURES, add_features

DEFAULT_MAKE = "Volkswagen"
TYPICAL_KM_PER_YEAR = 12_000  # used only to pre-fill a sensible mileage
THIN_DATA_LISTINGS = 10  # fewer training listings than this -> show a caution
OFFER_LABELS = {
    "Used": "Used",
    "Pre-registered": "Pre-registered (Tageszulassung)",
    "Demonstration": "Demonstration car",
    "Employee's car": "Employee's car (Jahreswagen)",
}
BAND_LABELS = {"<10k": "under €10,000", "10k-30k": "€10,000–30,000", ">30k": "over €30,000"}
INPUT_DTYPES = {
    "mileage": "int64", "year": "int64", "hp": "float64",
    "make": "str", "model": "str", "fuel": "str", "gear": "str", "offerType": "str",
}


# ======================================================================== loading
@st.cache_resource(show_spinner="Loading model ...")
def load_pipeline(path: str = str(MODEL_PATH)):
    """The fitted pipeline: raw car attributes in, price in EUR out (one shared copy)."""
    return joblib.load(path)


@st.cache_data
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


# ======================================================================== prediction helpers
def build_input_frame(car: dict) -> pd.DataFrame:
    """One-row DataFrame with exactly the raw columns and dtypes used in training.

    Missing optional values (``None`` for hp, fuel or gear) are allowed; the pipeline
    imputes them from training-set statistics, exactly as during evaluation.
    """
    unknown = set(car) - set(INPUT_FEATURES)
    if unknown:
        raise ValueError(f"Unexpected inputs: {sorted(unknown)}")
    row = {col: car.get(col) for col in INPUT_FEATURES}
    return pd.DataFrame([row], columns=INPUT_FEATURES).astype(INPUT_DTYPES)


def predict_price(pipeline, car: dict) -> float:
    """Predicted asking price in EUR for one car."""
    return float(pipeline.predict(build_input_frame(car))[0])


def price_band(price: float) -> str:
    """Same bands as train.py's MAE_by_price_band."""
    if price < 10_000:
        return "<10k"
    return "10k-30k" if price < 30_000 else ">30k"


def band_mae(metadata: dict, price: float) -> tuple[str, float]:
    """Test-set MAE for cars in the predicted price band (falls back to overall MAE)."""
    metrics = metadata["test_metrics"]
    band = price_band(price)
    return band, float(metrics.get("MAE_by_price_band", {}).get(band, metrics["MAE"]))


def input_warnings(car: dict, model_info: dict) -> list[str]:
    """Plain-language cautions when the inputs are outside what the model has seen."""
    notes = []
    age = max(REFERENCE_YEAR - car["year"], 1)
    if car["mileage"] / age > MAX_KM_PER_YEAR:
        notes.append(
            f"{car['mileage'] / age:,.0f} km per year is above the {MAX_KM_PER_YEAR:,} km/year "
            "cut-off used in training, so this estimate is an extrapolation."
        )
    if model_info["n_listings"] < THIN_DATA_LISTINGS:
        notes.append(
            f"Only {model_info['n_listings']} training listing(s) for this model; "
            "the estimate leans on make-level averages."
        )
    if not model_info["year_min"] <= car["year"] <= model_info["year_max"]:
        notes.append(
            f"Training data has this model only from {model_info['year_min']} to "
            f"{model_info['year_max']}."
        )
    hp_min, hp_max = model_info.get("hp_min"), model_info.get("hp_max")
    if car.get("hp") is not None and hp_min is not None and not hp_min <= car["hp"] <= hp_max:
        notes.append(f"Training listings for this model range from {hp_min:.0f} to {hp_max:.0f} hp.")
    return notes


def euro(value: float) -> str:
    return f"€{value:,.0f}"


# ======================================================================== UI helpers
def model_options(metadata: dict, make: str) -> list[str]:
    """Models of a make, alphabetical, with 'Unknown' (shown as 'Other') last."""
    return sorted(metadata["makes"][make]["models"], key=lambda m: (m == UNKNOWN_MODEL, m.lower()))


def model_label(model: str) -> str:
    return "Other / not specified" if model == UNKNOWN_MODEL else model


def most_listed(models: dict) -> str:
    return max(models, key=lambda m: models[m]["n_listings"])


def render_predictor(pipeline, metadata: dict) -> None:
    ranges = metadata["ranges"]
    options = metadata["options"]
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Car details")
        makes = list(metadata["makes"])
        make = st.selectbox(
            "Make", makes, index=makes.index(DEFAULT_MAKE) if DEFAULT_MAKE in makes else 0, key="make"
        )
        models = model_options(metadata, make)
        model = st.selectbox(
            "Model", models,
            index=models.index(most_listed(metadata["makes"][make]["models"])),
            format_func=model_label,
            key=f"model::{make}",  # new key per make -> resets cleanly when make changes
        )
        info = metadata["makes"][make]["models"][model]
        # Keys include make+model so defaults refresh to the new model's typical values.
        k = f"{make}::{model}"

        year_min, year_max = int(ranges["year"]["min"]), int(ranges["year"]["max"])
        default_year = int(np.clip(REFERENCE_YEAR - 4, info["year_min"], info["year_max"]))
        col_a, col_b = st.columns(2)
        year = col_a.slider("Registration year", year_min, year_max, default_year, key=f"year::{k}")
        default_mileage = int(round(TYPICAL_KM_PER_YEAR * max(REFERENCE_YEAR - default_year, 1), -3))
        mileage = col_b.number_input(
            "Mileage (km)", min_value=0, max_value=MAX_MILEAGE, value=default_mileage,
            step=1_000, key=f"mileage::{k}",
        )

        hp_default = info["hp_median"] or ranges["hp"]["median"]
        hp_max = int(np.ceil(ranges["hp"]["max"] / 50) * 50)
        col_c, col_d = st.columns(2)
        hp = col_c.number_input(
            "Horsepower (hp)", min_value=MIN_PLAUSIBLE_HP, max_value=hp_max,
            value=int(hp_default), step=5, key=f"hp::{k}",
            help="Pre-filled with the median for this model in the training data.",
        )
        fuel_default = info["fuel_mode"] if info["fuel_mode"] in options["fuel"] else options["fuel"][0]
        fuel = col_d.selectbox(
            "Fuel", options["fuel"], index=options["fuel"].index(fuel_default), key=f"fuel::{k}"
        )

        col_e, col_f = st.columns(2)
        gear_default = info["gear_mode"] if info["gear_mode"] in options["gear"] else options["gear"][0]
        gear = col_e.selectbox(
            "Gearbox", options["gear"], index=options["gear"].index(gear_default), key=f"gear::{k}"
        )
        offer_type = col_f.selectbox(
            "Listing type", options["offerType"], index=options["offerType"].index("Used"),
            format_func=lambda o: OFFER_LABELS.get(o, o), key=f"offer::{k}",
        )

    car = {
        "mileage": int(mileage), "make": make, "model": model, "fuel": fuel, "gear": gear,
        "offerType": offer_type, "hp": float(hp), "year": int(year),
    }
    price = predict_price(pipeline, car)
    band, mae = band_mae(metadata, price)

    with right:
        st.subheader("Estimated price")
        st.metric("Predicted asking price", euro(price), border=True)
        low, high = max(price - mae, 0), price + mae
        st.markdown(f"**Likely range:** {euro(low)} – {euro(high)} &nbsp;(± {euro(mae)})")
        st.caption(
            f"± is the model's mean absolute error on held-out test cars priced {BAND_LABELS[band]}. "
            "Prices reflect German AutoScout24 listings collected in 2021."
        )
        for note in input_warnings(car, info):
            st.warning(note)

        with st.expander("How the model sees this car"):
            engineered = add_features(build_input_frame(car)).iloc[0]
            st.dataframe(
                pd.DataFrame({
                    "Feature": ["Car age (years)", "Km per year", "Brand tier",
                                "Electric / hybrid", "Nearly new", "Training listings for this model"],
                    "Value": [
                        f"{engineered['car_age']:.0f}", f"{engineered['km_per_year']:,.0f}",
                        engineered["brand_tier"], "yes" if engineered["is_electrified"] == 1 else "no",
                        "yes" if engineered["is_nearly_new"] == 1 else "no", f"{info['n_listings']:,}",
                    ],
                }),
                hide_index=True,
            )
            st.caption(
                "Computed with the same `add_features()` function the training pipeline uses."
            )


def render_insights(metadata: dict) -> None:
    st.subheader("How good is the model?")
    if METRICS_PATH.exists():
        report = load_json(str(METRICS_PATH))
        table = pd.DataFrame(
            [{"Model": name, "MAE (EUR)": f"{m['MAE']:,.0f}", "RMSE (EUR)": f"{m['RMSE']:,.0f}",
              "R²": f"{m['R2']:.3f}", "Median error": f"{m['MedAPE_%']:.1f}%"}
             for name, m in report["test"].items()]
        )
        st.dataframe(table, hide_index=True)
        st.caption(
            f"Evaluated on {report['n_test']:,} held-out listings never seen in training. "
            f"The app uses {metadata['model_name']}; Ridge is the linear baseline."
        )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("#### What drives the price (SHAP)")
        st.image(str(SHAP_SUMMARY_PATH), width="stretch")
        st.markdown(
            "Each dot is one test car. Position shows how much a feature pushed that car's "
            "predicted price up (right) or down (left); colour shows the feature's value. "
            "**Horsepower** and **car age** matter most, followed by the specific **make and "
            "model** and **mileage**. A SHAP value of +0.10 means about +10.5% on the price."
        )
    with col_b:
        st.markdown("#### Predicted vs. actual price")
        st.image(str(ACTUAL_VS_PREDICTED_PATH), width="stretch")
        st.markdown(
            "Each dot is one test car; the closer to the diagonal, the better. Errors are "
            "roughly proportional to price, which is why the log scale shows an even band. "
            "The few cars far from the line are mostly rare or unusual listings."
        )

    with st.expander("Limitations"):
        st.markdown(
            "- Trained on German AutoScout24 listings (2011–2021 registrations), prices as of 2021.\n"
            "- Asking prices, not final sale prices.\n"
            "- Cars above €200,000, quadricycles and non-cars were excluded during cleaning.\n"
            "- No information on trim, condition, colour, options or accident history."
        )


def main() -> None:
    st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="wide")
    st.title("Used car price predictor")
    st.caption(
        "XGBoost model trained on ~35,000 German used-car listings. "
        "Change any input and the estimate updates instantly."
    )

    metadata = load_json(str(METADATA_PATH))
    if metadata.get("input_features") != INPUT_FEATURES:
        st.error("The saved model was trained on different inputs than this app sends. Re-run `python -m src.train`.")
        st.stop()
    pipeline = load_pipeline()

    tab_predict, tab_insights = st.tabs(["Price estimate", "Model insights"])
    with tab_predict:
        render_predictor(pipeline, metadata)
    with tab_insights:
        render_insights(metadata)


if __name__ == "__main__":
    main()
