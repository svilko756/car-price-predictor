"""Tests for app.py: prediction helpers, plus a headless run of the Streamlit UI."""

import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from src.config import METADATA_PATH, MODEL_PATH, PROJECT_ROOT
from src.features import INPUT_FEATURES

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and METADATA_PATH.exists()), reason="run `python -m src.train` first"
)

GOLF = {
    "mileage": 60_000, "make": "Volkswagen", "model": "Golf", "fuel": "Gasoline",
    "gear": "Manual", "offerType": "Used", "hp": 110.0, "year": 2017,
}


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metadata():
    return app.load_json(str(METADATA_PATH))


# ---------------------------------------------------------------- helpers
def test_input_frame_matches_training_schema():
    frame = app.build_input_frame(GOLF)
    assert list(frame.columns) == INPUT_FEATURES
    assert frame["hp"].dtype == "float64" and frame["year"].dtype == "int64"


def test_input_frame_rejects_unknown_fields():
    with pytest.raises(ValueError):
        app.build_input_frame({**GOLF, "colour": "red"})


def test_sample_prediction_is_plausible(pipeline):
    price = app.predict_price(pipeline, GOLF)
    assert np.isfinite(price)
    assert 8_000 < price < 25_000  # a 2017 Golf with 60k km


def test_prediction_is_monotone_in_age(pipeline):
    newer = app.predict_price(pipeline, {**GOLF, "year": 2019, "mileage": 30_000})
    older = app.predict_price(pipeline, {**GOLF, "year": 2013, "mileage": 120_000})
    assert newer > older


def test_missing_optional_inputs_are_imputed(pipeline):
    price = app.predict_price(pipeline, {**GOLF, "hp": None, "fuel": None, "gear": None})
    assert np.isfinite(price) and price > 0


def test_band_mae_uses_price_band(metadata):
    band, mae = app.band_mae(metadata, 5_000)
    assert band == "<10k"
    assert mae == metadata["test_metrics"]["MAE_by_price_band"]["<10k"]


def test_warnings_flag_extreme_mileage_and_thin_data():
    info = {"n_listings": 3, "year_min": 2011, "year_max": 2021, "hp_min": 100.0, "hp_max": 150.0}
    notes = app.input_warnings({**GOLF, "year": 2021, "mileage": 90_000, "hp": 300.0}, info)
    text = " ".join(notes)
    assert "km per year" in text and "training listing" in text and "hp" in text


def test_no_warnings_for_a_typical_car(metadata):
    info = metadata["makes"]["Volkswagen"]["models"]["Golf"]
    assert app.input_warnings(GOLF, info) == []


# ---------------------------------------------------------------- headless UI
@pytest.fixture
def ui():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    return at.run()


def test_app_renders_without_errors(ui):
    assert not ui.exception
    assert not ui.error
    price = ui.metric[0].value
    assert price.startswith("€")
    assert len(ui.tabs) == 2


def test_changing_make_filters_models(ui, metadata):
    ui.selectbox(key="make").set_value("BMW").run()
    assert not ui.exception
    model_box = ui.selectbox(key="model::BMW")
    expected = {app.model_label(m) for m in metadata["makes"]["BMW"]["models"]}
    assert set(model_box.options) == expected
    assert ui.metric[0].value.startswith("€")
