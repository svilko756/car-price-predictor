"""Tests for app.py: prediction helpers, plus a headless run of the Streamlit UI."""

import re

import joblib
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from src.cleaning import MAX_MILEAGE, MIN_PLAUSIBLE_HP
from src.config import METADATA_PATH, MODEL_PATH, PROJECT_ROOT
from src.features import INPUT_FEATURES

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and METADATA_PATH.exists()), reason="run `python -m src.train` first"
)

GOLF = {
    "mileage": 140_000, "make": "Volkswagen", "model": "Golf", "fuel": "Diesel",
    "gear": "Manual", "hp": 116.0, "year": 2017,
}


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metadata():
    return app.load_json(str(METADATA_PATH))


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
    assert 5_000 < price < 20_000


def test_prediction_is_monotone_in_age(pipeline):
    newer = app.predict_price(pipeline, {**GOLF, "year": 2022, "mileage": 60_000})
    older = app.predict_price(pipeline, {**GOLF, "year": 2010, "mileage": 240_000})
    assert newer > older


def test_missing_optional_inputs_are_imputed(pipeline):
    price = app.predict_price(pipeline, {**GOLF, "hp": None, "fuel": None, "gear": None})
    assert np.isfinite(price) and price > 0


def test_band_mae_uses_price_band(metadata):
    band, mae = app.band_mae(metadata, 5_000)
    assert band == "<10k"
    assert mae == metadata["test_metrics"]["MAE_by_price_band"]["<10k"]


def test_warnings_flag_extreme_mileage_and_thin_data():
    info = {"n_listings": 3, "year_min": 2005, "year_max": 2025, "hp_min": 100.0, "hp_max": 150.0}
    notes = app.input_warnings({**GOLF, "year": 2025, "mileage": 90_000, "hp": 300.0}, info)
    text = " ".join(notes)
    assert "km per year" in text and "training listing" in text and "hp" in text


def test_no_warnings_for_a_typical_car(metadata):
    info = metadata["makes"]["Volkswagen"]["models"]["Golf"]
    assert app.input_warnings(GOLF, info) == []


def _jpeg(color) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (12, 8), color).save(buffer, format="JPEG")
    return buffer.getvalue()


FAKE_PHOTO = _jpeg("grey")


@pytest.fixture(autouse=True)
def photo_lookups(monkeypatch):
    from src import images

    calls = []

    def fake_fetch(make, model, year):
        calls.append((make, model, year))
        return FAKE_PHOTO

    monkeypatch.setattr(images, "fetch_real_car_photo", fake_fetch)
    st.cache_resource.clear()
    yield calls
    st.cache_resource.clear()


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


def test_year_input_is_bounded_2000_to_2026(ui):
    slider = ui.slider[0]
    assert slider.label == "Registration year"
    assert (slider.min, slider.max) == (2000, 2026)


def test_no_german_dataset_text_on_screen(ui):
    text = " ".join(str(e.value) for kind in ("caption", "markdown") for e in getattr(ui, kind))
    assert "Bulgarian" in text
    assert "German" not in text and "AutoScout" not in text


def _ui_text(ui) -> str:
    kinds = ("title", "subheader", "caption", "markdown", "info", "warning", "button",
             "selectbox", "slider", "number_input", "metric", "tabs", "expander")
    parts = []
    for kind in kinds:
        for element in getattr(ui, kind):
            parts += [str(getattr(element, attr, "")) for attr in ("label", "value", "body")]
    return " ".join(parts)


def test_ui_text_is_english_without_emojis(ui):
    text = _ui_text(ui)
    assert not re.search("[\u0400-\u04FF]", text), "Cyrillic text on screen"
    assert not re.search("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", text), "emoji on screen"


def test_app_boots_without_warnings(ui):
    assert not ui.exception and not ui.error
    assert not ui.warning


def test_end_to_end_golf_diesel_automatic(ui, metadata):
    ui.selectbox(key="make").set_value("Volkswagen").run()
    ui.selectbox(key="model::Volkswagen").set_value("Golf").run()
    k = "Volkswagen::Golf"
    ui.slider(key=f"year::{k}").set_value(2018)
    ui.number_input(key=f"mileage::{k}").set_value(140_000)
    ui.number_input(key=f"hp::{k}").set_value(150)
    ui.selectbox(key=f"fuel::{k}").set_value("Diesel")
    ui.selectbox(key=f"gear::{k}").set_value("Automatic")
    ui.run()
    assert not ui.exception and not ui.error

    price = int(ui.metric[0].value.lstrip("€").replace(",", ""))
    assert 6_000 < price < 25_000
    _, mae = app.band_mae(metadata, price)
    (range_text,) = [m.value for m in ui.markdown if "Likely range" in m.value]
    low, high = (int(v.replace(",", "")) for v in re.findall(r"€([\d,]+) – €([\d,]+)", range_text)[0])
    # The shown price is rounded to whole euros, so allow EUR 1 of rounding.
    assert abs(low - (price - mae)) <= 1 and abs(high - (price + mae)) <= 1
    assert f"± {app.euro(mae)}" in range_text


def test_model_insight_images_load(ui):
    charts = [img for img in ui.get("image") if img.proto.imgs[0].url.endswith(".png")]
    assert len(charts) == 2


def test_changing_make_filters_models(ui, metadata):
    ui.selectbox(key="make").set_value("BMW").run()
    assert not ui.exception
    model_box = ui.selectbox(key="model::BMW")
    expected = {app.model_label(m) for m in metadata["makes"]["BMW"]["models"]}
    assert set(model_box.options) == expected
    assert ui.metric[0].value.startswith("€")


def _car_photos(ui):
    return [img.proto.imgs[0] for img in ui.get("image") if not img.proto.imgs[0].url.endswith(".png")]


def _placeholders(ui) -> list[str]:
    return [m.value for m in ui.markdown if "aspect-ratio" in m.value]


def _settle(ui, timeout_s: float = 5.0):
    import time

    deadline = time.monotonic() + timeout_s
    while _placeholders(ui) and time.monotonic() < deadline:
        time.sleep(0.02)
        ui.run()
    return ui


def _visible_text(ui) -> str:
    return re.sub(r"<[^>]+>", " ", _ui_text(ui))


def test_price_first_then_a_placeholder_then_the_photo(ui, photo_lookups):
    assert not ui.exception and not ui.error
    assert ui.metric[0].value.startswith("€")
    assert _car_photos(ui) or _placeholders(ui)
    (photo,) = _car_photos(_settle(ui))
    assert photo.caption == "2022 Volkswagen Golf"
    assert "/media/" in photo.url and not photo.url.startswith("http")
    assert photo_lookups == [("Volkswagen", "Golf", 2022)]


def test_placeholder_is_a_plain_panel_with_the_caption(ui, monkeypatch):
    from src.photo_loader import PENDING, PhotoLoader

    monkeypatch.setattr(PhotoLoader, "get", lambda self, key: (PENDING, None))
    ui.run()
    assert _car_photos(ui) == []
    (panel,) = _placeholders(ui)
    assert "2022 Volkswagen Golf" in panel and "<img" not in panel


def test_photo_follows_the_car_and_is_kept(ui, photo_lookups):
    _settle(ui)
    ui.number_input(key="mileage::Volkswagen::Golf").set_value(200_000).run()
    assert len(photo_lookups) == 1 and _car_photos(ui)
    ui.slider(key="year::Volkswagen::Golf").set_value(2005).run()
    (photo,) = _car_photos(_settle(ui))
    assert photo.caption == "2005 Volkswagen Golf"
    ui.slider(key="year::Volkswagen::Golf").set_value(2022).run()
    assert _car_photos(ui) and not _placeholders(ui)
    assert photo_lookups == [("Volkswagen", "Golf", 2022), ("Volkswagen", "Golf", 2005)]


def test_unknown_model_searches_for_the_make_only():
    assert app.photo_key({**GOLF, "model": app.UNKNOWN_MODEL}) == ("Volkswagen", "", 2017)
    assert app.photo_key(GOLF) == ("Volkswagen", "Golf", 2017)


def test_no_photo_renders_nothing(monkeypatch):
    from src import images

    monkeypatch.setattr(images, "fetch_real_car_photo", lambda make, model, year: None)
    at = _settle(AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run())
    assert not at.exception and not at.error
    assert at.metric[0].value.startswith("€")
    assert _car_photos(at) == [] and _placeholders(at) == []


def test_failed_search_shows_no_error_and_no_photo(monkeypatch):
    from src import images

    def rate_limited(make, model, year):
        raise images.PhotoSearchUnavailable("RatelimitException: 202 Ratelimit")

    monkeypatch.setattr(images, "fetch_real_car_photo", rate_limited)
    at = _settle(AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run())
    assert not at.exception and not at.error and not at.warning
    assert at.metric[0].value.startswith("€")
    assert _car_photos(at) == [] and _placeholders(at) == []


def test_no_ai_titles_or_disclaimers(ui):
    _settle(ui)
    text = _visible_text(ui).lower()
    for phrase in ("ai-generated", "ai generated", "illustration", "preview", "visualization",
                   "may be busy", "45 seconds", "pollinations", "reference photo", "free limit"):
        assert phrase not in text
    assert [b.label for b in ui.button] == ["Clear History"]


def _entry(year=2017, price=10_000, **car):
    return app.history_entry({**GOLF, "year": year, **car}, price, price - 1_000, price + 1_000)


def test_history_entry_has_the_requested_columns():
    entry = app.history_entry(GOLF, 12_345.6, 9_000.4, 15_700.9)
    assert entry == {
        "Make": "Volkswagen", "Model": "Golf", "Year": 2017, "Mileage (km)": 140_000,
        "Power (hp)": 116, "Fuel": "Diesel", "Transmission": "Manual",
        "Estimated Price (EUR)": 12_346, "Price Range (EUR)": "9,000 – 15,701",
    }
    assert app.history_entry({**GOLF, "model": app.UNKNOWN_MODEL}, 1, 0, 2)["Model"] == "Other / not specified"


def test_history_is_newest_first_and_skips_consecutive_duplicates():
    history = app.add_to_history([], _entry(2017))
    history = app.add_to_history(history, _entry(2017))
    assert len(history) == 1
    history = app.add_to_history(history, _entry(2005))
    history = app.add_to_history(history, _entry(2017))
    assert [e["Year"] for e in history] == [2017, 2005, 2017]


def test_history_keeps_the_10_most_recent():
    history = []
    for year in range(2001, 2013):
        history = app.add_to_history(history, _entry(year))
    assert [e["Year"] for e in history] == list(range(2012, 2002, -1))


def test_history_input_is_not_modified():
    history = [_entry(2005)]
    app.add_to_history(history, _entry(2017))
    assert [e["Year"] for e in history] == [2005]


def test_history_grows_with_each_new_car_in_the_app(ui):
    (first,) = ui.session_state["history"]
    assert (first["Make"], first["Model"], first["Year"]) == ("Volkswagen", "Golf", 2022)
    assert first["Estimated Price (EUR)"] == int(ui.metric[0].value.strip("€").replace(",", ""))
    ui.run()
    assert len(ui.session_state["history"]) == 1
    ui.slider(key="year::Volkswagen::Golf").set_value(2005).run()
    ui.number_input(key="mileage::Volkswagen::Golf").set_value(200_000).run()
    years_km = [(e["Year"], e["Mileage (km)"]) for e in ui.session_state["history"]]
    assert years_km == [(2005, 200_000), (2005, 60_000), (2022, 60_000)]


def test_history_in_the_app_is_capped_at_10(ui):
    for year in range(2005, 2017):
        ui.slider(key="year::Volkswagen::Golf").set_value(year).run()
    history = ui.session_state["history"]
    assert len(history) == 10 and history[0]["Year"] == 2016 and history[-1]["Year"] == 2007


HISTORY_COLUMNS = ["Make", "Model", "Year", "Mileage (km)", "Power (hp)", "Fuel", "Transmission",
                   "Estimated Price (EUR)", "Price Range (EUR)"]


def _history_table(ui):
    tables = [df.value for df in ui.dataframe if "Estimated Price (EUR)" in df.value.columns]
    assert len(tables) == 1
    return tables[0]


def test_history_table_shows_the_current_car_on_load(ui):
    assert "Recent estimates" in [h.value for h in ui.subheader]
    table = _history_table(ui)
    assert list(table.columns) == HISTORY_COLUMNS
    assert len(table) == 1
    row = table.iloc[0]
    assert (row["Make"], row["Model"], row["Year"]) == ("Volkswagen", "Golf", 2022)
    assert f"€{row['Estimated Price (EUR)']:,}" == ui.metric[0].value


def test_history_table_follows_the_session_newest_first(ui):
    ui.slider(key="year::Volkswagen::Golf").set_value(2005).run()
    ui.number_input(key="mileage::Volkswagen::Golf").set_value(200_000).run()
    table = _history_table(ui)
    assert table.to_dict("records") == ui.session_state["history"]
    assert list(table["Year"]) == [2005, 2005, 2022]
    assert list(table["Mileage (km)"]) == [200_000, 60_000, 60_000]
    assert table["Price Range (EUR)"].str.match(r"^[\d,]+ – [\d,]+$").all()


def test_history_table_formats_numbers_for_reading(ui):
    import json

    (table,) = [df for df in ui.dataframe if "Estimated Price (EUR)" in df.value.columns]
    formats = {name: col["type_config"]["format"]
               for name, col in json.loads(table.proto.columns).items() if "type_config" in col}
    assert formats == {"Year": "plain", "Mileage (km)": "localized", "Power (hp)": "plain",
                       "Estimated Price (EUR)": "localized"}


def _cars_in_history(ui):
    return [(e["Year"], e["Mileage (km)"]) for e in ui.session_state["history"]]


def test_two_different_cars_give_two_entries_newest_first(ui):
    assert _cars_in_history(ui) == [(2022, 60_000)]
    ui.slider(key="year::Volkswagen::Golf").set_value(2008).run()
    assert _cars_in_history(ui) == [(2008, 60_000), (2022, 60_000)]
    assert ui.session_state["history"][0]["Estimated Price (EUR)"] < ui.session_state["history"][1]["Estimated Price (EUR)"]


def test_same_car_twice_in_a_row_adds_no_duplicate(ui):
    ui.slider(key="year::Volkswagen::Golf").set_value(2008).run()
    ui.slider(key="year::Volkswagen::Golf").set_value(2008).run()
    ui.number_input(key="mileage::Volkswagen::Golf").set_value(60_000).run()
    ui.run()
    assert _cars_in_history(ui) == [(2008, 60_000), (2022, 60_000)]


def test_clear_history_empties_it_until_the_car_changes(ui):
    ui.slider(key="year::Volkswagen::Golf").set_value(2008).run()
    assert len(ui.session_state["history"]) == 2
    ui.button(key="clear_history").click().run()
    assert ui.session_state["history"] == []
    assert [df for df in ui.dataframe if "Estimated Price (EUR)" in df.value.columns] == []
    assert any("History cleared" in c.value for c in ui.caption)
    assert not ui.exception and ui.metric[0].value.startswith("€")
    ui.run()
    assert ui.session_state["history"] == []
    ui.slider(key="year::Volkswagen::Golf").set_value(2012).run()
    assert _cars_in_history(ui) == [(2012, 60_000)]
    ui.slider(key="year::Volkswagen::Golf").set_value(2008).run()
    assert _cars_in_history(ui) == [(2008, 60_000), (2012, 60_000)]


@pytest.mark.parametrize("year,mileage,hp,km_warning", [
    (2000, 400_000, MIN_PLAUSIBLE_HP, False),
    (2026, 0, "max", False),
    (2026, MAX_MILEAGE, MIN_PLAUSIBLE_HP, True),
    (2000, 0, "max", False),
], ids=["old_400k_km", "new_0_km", "new_max_km", "old_0_km_max_hp"])
def test_extreme_inputs_in_the_ui_show_a_valid_price_and_range(ui, year, mileage, hp, km_warning):
    ui.selectbox(key="model::Volkswagen").set_value("Golf").run()
    k = "Volkswagen::Golf"
    hp_box = ui.number_input(key=f"hp::{k}")
    hp = hp_box.max if hp == "max" else hp
    ui.slider(key=f"year::{k}").set_value(year)
    ui.number_input(key=f"mileage::{k}").set_value(mileage)
    hp_box.set_value(hp)
    ui.run()
    assert not ui.exception and not ui.error

    price = int(ui.metric[0].value.lstrip("€").replace(",", ""))
    (range_text,) = [m.value for m in ui.markdown if "Likely range" in m.value]
    low, high = (int(v.replace(",", "")) for v in re.findall(r"€([\d,]+) – €([\d,]+)", range_text)[0])
    assert 0 < price and 0 <= low <= price <= high
    assert any("km per year" in w.value for w in ui.warning) == km_warning
    newest = ui.session_state["history"][0]
    assert (newest["Year"], newest["Mileage (km)"], newest["Power (hp)"]) == (year, mileage, hp)
    assert newest["Estimated Price (EUR)"] == price


def test_smoke_boot_price_range_shap_and_comparison_table(ui, metadata):
    assert not ui.exception and not ui.error
    price = int(ui.metric[0].value.lstrip("€").replace(",", ""))
    _, mae = app.band_mae(metadata, price)
    (range_text,) = [m.value for m in ui.markdown if "Likely range" in m.value]
    assert f"± {app.euro(mae)}" in range_text

    assert any("What drives the price (SHAP)" in m.value for m in ui.markdown)
    assert len([i for i in ui.get("image") if i.proto.imgs[0].url.endswith(".png")]) == 2

    table = [df for df in ui.dataframe if "Estimated Price (EUR)" in df.value.columns]
    assert len(table) == 1 and len(table[0].value) == 1
    ui.slider(key="year::Volkswagen::Golf").set_value(2015).run()
    table = [df for df in ui.dataframe if "Estimated Price (EUR)" in df.value.columns]
    assert not ui.exception and list(table[0].value["Year"]) == [2015, 2022]
