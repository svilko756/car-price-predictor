"""Backend tests: the saved artifacts and the exact prediction path app.py uses."""

import statistics
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
import xgboost
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import InconsistentVersionWarning

import app
from src.cleaning import MAX_MILEAGE, MAX_PRICE, MAX_YEAR, MIN_PLAUSIBLE_HP, MIN_PRICE, MIN_YEAR
from src.config import METADATA_PATH, MODEL_PATH, REFERENCE_YEAR
from src.features import DEFAULT_TIER, INPUT_FEATURES, FeatureBuilder, GroupImputer, add_features

LATENCY_BUDGET_MS = 100

CARS = {
    "VW Golf": dict(make="Volkswagen", model="Golf", fuel="Gasoline", gear="Manual", hp=116.0),
    "BMW 320": dict(make="BMW", model="320", fuel="Diesel", gear="Automatic", hp=190.0),
    "Opel Corsa": dict(make="Opel", model="Corsa", fuel="Gasoline", gear="Manual", hp=90.0),
    "Audi A4": dict(make="Audi", model="A4", fuel="Diesel", gear="Automatic", hp=150.0),
    "Skoda Octavia": dict(make="Skoda", model="Octavia", fuel="Diesel", gear="Manual", hp=150.0),
}
BASE = dict(year=2017, mileage=120_000)


def car(name: str = "VW Golf", **changes) -> dict:
    return {**BASE, **CARS[name], **changes}


@pytest.fixture(scope="module")
def pipeline():
    return app.load_pipeline()


@pytest.fixture(scope="module")
def metadata():
    return app.load_json(str(METADATA_PATH))


def predict(pipeline, data: dict) -> float:
    return app.predict_price(pipeline, data)


def assert_valid_price(price: float) -> None:
    assert isinstance(price, float)
    assert np.isfinite(price), f"price is {price}"
    assert 0.5 * MIN_PRICE < price < 1.25 * MAX_PRICE, f"implausible price {price:,.0f}"


def test_model_loads_without_version_warnings():
    assert MODEL_PATH.exists()
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(MODEL_PATH)
    assert isinstance(model, TransformedTargetRegressor)


def test_pipeline_structure(pipeline):
    inner = pipeline.regressor_
    assert list(inner.named_steps) == ["pre", "model"]
    pre = inner.named_steps["pre"]
    assert list(pre.named_steps) == ["impute", "features", "encode"]
    assert isinstance(pre.named_steps["impute"], GroupImputer)
    assert isinstance(pre.named_steps["features"], FeatureBuilder)
    assert isinstance(inner.named_steps["model"], xgboost.XGBRegressor)
    assert pipeline.func is np.log1p and pipeline.inverse_func is np.expm1


def test_model_has_age_mileage_and_hp_constraints(pipeline):
    booster = pipeline.regressor_.named_steps["model"]
    assert booster.get_params()["monotone_constraints"] == {"car_age": -1, "mileage": -1, "hp": 1}
    feature_names = list(booster.get_booster().feature_names)
    assert {"car_age", "mileage", "hp"} <= set(feature_names)
    # Derived features would undo the guarantee: km_per_year mixes age and mileage,
    # log_hp would let hp act through a second, unconstrained column.
    assert not {"km_per_year", "log_hp", "log_mileage"} & set(feature_names)


def test_metadata_has_expected_keys(metadata):
    expected = {
        "model_name", "trained_at", "reference_year", "n_train", "input_features", "versions",
        "test_metrics", "prediction_interval_80", "options", "input_bounds", "ranges",
        "top_features", "makes",
    }
    assert expected <= set(metadata)
    assert metadata["input_features"] == INPUT_FEATURES
    assert metadata["reference_year"] == REFERENCE_YEAR
    assert {"MAE", "RMSE", "R2"} <= set(metadata["test_metrics"])
    assert {"fuel", "gear"} == set(metadata["options"])
    assert {"year", "mileage", "hp", "price"} <= set(metadata["ranges"])


def test_metadata_year_bounds_are_2000_to_2026(metadata):
    assert metadata["input_bounds"]["year"] == {"min": 2000, "max": 2026}
    assert (MIN_YEAR, MAX_YEAR) == (2000, 2026)
    assert 2000 <= metadata["ranges"]["year"]["min"] <= metadata["ranges"]["year"]["max"] <= 2026


def test_metadata_versions_match_environment(metadata):
    assert metadata["versions"]["sklearn"] == sklearn.__version__
    assert metadata["versions"]["xgboost"] == xgboost.__version__


def test_metadata_make_model_structure(metadata):
    assert len(metadata["makes"]) > 40
    assert "VW" not in metadata["makes"]
    for make, entry in metadata["makes"].items():
        assert entry["models"], f"{make} has no models"
        assert entry["n_listings"] == sum(m["n_listings"] for m in entry["models"].values())
    golf = metadata["makes"]["Volkswagen"]["models"]["Golf"]
    assert {"n_listings", "hp_median", "fuel_mode", "gear_mode", "year_min", "year_max"} <= set(golf)


@pytest.mark.parametrize("name", CARS)
def test_sample_cars_get_valid_positive_prices(pipeline, name):
    assert_valid_price(predict(pipeline, car(name)))


def test_app_helper_uses_the_shared_feature_function(pipeline):
    data = car("BMW 320", hp=None)
    frame = app.build_input_frame(data)
    pre, booster = pipeline.regressor_.named_steps["pre"], pipeline.regressor_.named_steps["model"]
    imputed = pre.named_steps["impute"].transform(frame)
    engineered = add_features(imputed)
    encoded = pre.named_steps["encode"].transform(engineered)
    manual = float(np.expm1(booster.predict(encoded))[0])
    assert predict(pipeline, data) == pytest.approx(manual, rel=1e-6)


def test_column_order_does_not_change_the_prediction(pipeline):
    frame = app.build_input_frame(car("Opel Corsa"))
    shuffled = frame[list(reversed(frame.columns))]
    assert pipeline.predict(shuffled)[0] == pipeline.predict(frame)[0]


def test_batch_prediction_matches_single_predictions(pipeline):
    frame = pd.concat([app.build_input_frame(car(n)) for n in CARS], ignore_index=True)
    batch = pipeline.predict(frame)
    singles = [predict(pipeline, car(n)) for n in CARS]
    np.testing.assert_allclose(batch, singles, rtol=1e-6)


@pytest.mark.parametrize("name", CARS)
def test_newer_car_is_worth_more_than_much_older(pipeline, name):
    new, old = predict(pipeline, car(name, year=2022)), predict(pipeline, car(name, year=2010))
    print(f"YEAR     {name:<14} 2022: EUR {new:>7,.0f}   2010: EUR {old:>7,.0f}   (+{new / old - 1:.0%})")
    assert new > old * 1.2


@pytest.mark.parametrize("name", CARS)
def test_low_mileage_is_worth_more_than_very_high(pipeline, name):
    low, high = predict(pipeline, car(name, mileage=20_000)), predict(pipeline, car(name, mileage=300_000))
    print(f"MILEAGE  {name:<14}  20k: EUR {low:>7,.0f}   300k: EUR {high:>7,.0f}   (+{low / high - 1:.0%})")
    assert low > high * 1.1


@pytest.mark.parametrize("name", CARS)
def test_more_horsepower_is_worth_more(pipeline, name):
    base_hp = CARS[name]["hp"]
    weak_hp, strong_hp = base_hp - 30, base_hp + 60
    weak = predict(pipeline, car(name, hp=weak_hp))
    strong = predict(pipeline, car(name, hp=strong_hp))
    print(f"POWER    {name:<14} {weak_hp:.0f}hp: EUR {weak:>7,.0f}   {strong_hp:.0f}hp: EUR {strong:>7,.0f}"
          f"   (+{strong / weak - 1:.0%})")
    assert strong > weak * 1.2


def _non_increasing(prices) -> list[tuple[int, float, float]]:
    return [(i, a, b) for i, (a, b) in enumerate(zip(prices, prices[1:])) if b > a]


@pytest.mark.parametrize("name", CARS)
@pytest.mark.parametrize("mileage", [0, 60_000, 200_000])
def test_price_never_rises_with_age_year_by_year(pipeline, name, mileage):
    years = range(MAX_YEAR, MIN_YEAR - 1, -1)
    frame = pd.concat([app.build_input_frame(car(name, year=y, mileage=mileage)) for y in years])
    prices = pipeline.predict(frame)
    assert _non_increasing(prices) == []


@pytest.mark.parametrize("name", CARS)
@pytest.mark.parametrize("year", [2005, 2017, REFERENCE_YEAR])
def test_price_never_falls_with_more_hp_in_5_hp_steps(pipeline, name, year):
    hps = range(40, 601, 5)
    frame = pd.concat([app.build_input_frame(car(name, year=year, hp=float(h))) for h in hps])
    prices = -pipeline.predict(frame)  # negate: "never falls" == "negated never rises"
    assert _non_increasing(prices) == []


@pytest.mark.parametrize("name", CARS)
@pytest.mark.parametrize("year", [2005, 2017, REFERENCE_YEAR])
def test_price_never_rises_with_mileage_in_5000_km_steps(pipeline, name, year):
    mileages = range(0, 500_001, 5_000)
    frame = pd.concat([app.build_input_frame(car(name, year=year, mileage=m)) for m in mileages])
    prices = pipeline.predict(frame)
    assert _non_increasing(prices) == []


def test_monotonicity_holds_for_many_real_listings(pipeline):
    meta = app.load_json(str(METADATA_PATH))
    rng = np.random.default_rng(0)
    pairs = [(mk, md) for mk, e in meta["makes"].items() for md in e["models"]]
    for i in rng.choice(len(pairs), size=min(200, len(pairs)), replace=False):
        make, model = pairs[i]
        info = meta["makes"][make]["models"][model]
        base = dict(make=make, model=model, fuel=info["fuel_mode"], gear=info["gear_mode"],
                    hp=info["hp_median"])
        ages = pd.concat([app.build_input_frame({**base, "year": y, "mileage": 80_000})
                          for y in range(MAX_YEAR, MIN_YEAR - 1, -1)])
        kms = pd.concat([app.build_input_frame({**base, "year": 2016, "mileage": m})
                         for m in range(0, 300_001, 20_000)])
        hps = pd.concat([app.build_input_frame({**base, "year": 2016, "mileage": 150_000, "hp": float(h)})
                         for h in range(40, 501, 20)])
        assert _non_increasing(pipeline.predict(ages)) == [], f"{make} {model}: age"
        assert _non_increasing(pipeline.predict(kms)) == [], f"{make} {model}: mileage"
        assert _non_increasing(-pipeline.predict(hps)) == [], f"{make} {model}: hp"


def test_extreme_inputs_give_valid_prices_and_ranges_for_every_model(pipeline):
    meta = app.load_json(str(METADATA_PATH))
    hp_max = int(np.ceil(meta["ranges"]["hp"]["max"] / 50) * 50)  # the app's hp input limit
    rows = [
        dict(make=make, model=model, fuel=info["fuel_mode"], gear=info["gear_mode"],
             year=year, mileage=mileage, hp=float(hp))
        for make, entry in meta["makes"].items()
        for model, info in entry["models"].items()
        for year in (MIN_YEAR, MAX_YEAR)
        for mileage in (0, 400_000, MAX_MILEAGE)
        for hp in (MIN_PLAUSIBLE_HP, hp_max)
    ]
    frame = pd.DataFrame(rows, columns=INPUT_FEATURES).astype(app.INPUT_DTYPES)
    prices = pipeline.predict(frame)
    assert len(prices) == len(rows) and np.isfinite(prices).all()
    assert prices.min() > 0.5 * MIN_PRICE
    for row, price in zip(rows, prices):
        _, mae = app.band_mae(meta, float(price))
        low, high = max(price - mae, 0), price + mae
        assert np.isfinite(mae) and mae > 0 and 0 <= low <= price <= high
        # Above the training cap the model extrapolates, so the app must show a caution.
        if price > MAX_PRICE:
            info = meta["makes"][row["make"]]["models"][row["model"]]
            assert app.input_warnings(row, info), f"{row} priced {price:,.0f} with no warning"


def test_brand_new_car_age_zero_mileage_zero(pipeline):
    data = car(year=REFERENCE_YEAR, mileage=0)
    engineered = add_features(app.build_input_frame(data)).iloc[0]
    assert engineered["car_age"] == 0
    assert engineered["km_per_year"] == 0
    assert engineered["log_mileage"] == 0
    numeric = engineered[["car_age", "km_per_year", "log_mileage", "log_hp"]].astype(float)
    assert np.isfinite(numeric).all()
    price = predict(pipeline, data)
    print(f"NEW CAR  Golf {REFERENCE_YEAR}, 0 km{'':<17} EUR {price:>7,.0f}")
    assert_valid_price(price)


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "Model That Does Not Exist"},
        {"make": "NoSuchMake", "model": "NoSuchModel"},
        {"model": "Unknown"},
        {"fuel": "Unobtainium"},
        {"gear": "Telepathic"},
    ],
    ids=["unseen_model", "unseen_make_and_model", "unknown_label", "unseen_fuel", "unseen_gear"],
)
def test_unseen_categories_do_not_crash(pipeline, changes):
    price = predict(pipeline, car(**changes))
    print(f"UNSEEN   {str(changes):<55} EUR {price:>7,.0f}")
    assert_valid_price(price)


def test_unseen_make_falls_back_to_default_brand_tier():
    engineered = add_features(app.build_input_frame(car(make="NoSuchMake")))
    assert engineered.loc[0, "brand_tier"] == DEFAULT_TIER


@pytest.mark.parametrize("missing", [None, np.nan], ids=["None", "nan"])
def test_missing_hp_is_imputed_with_training_median(pipeline, missing):
    impute = pipeline.regressor_.named_steps["pre"].named_steps["impute"]
    golf_median = impute.lookups_["hp"][0]["Volkswagen\x1fGolf"]
    price = predict(pipeline, car(hp=missing))
    assert_valid_price(price)
    assert price == predict(pipeline, car(hp=float(golf_median)))


def test_all_optional_inputs_missing_for_unseen_make(pipeline):
    data = car(make="NoSuchMake", model="NoSuchModel", hp=None, fuel=None, gear=None)
    price = predict(pipeline, data)
    print(f"MISSING  unseen make, no hp/fuel/gear{'':<19} EUR {price:>7,.0f}")
    assert_valid_price(price)


def test_unexpected_input_field_is_rejected(pipeline):
    with pytest.raises(ValueError):
        predict(pipeline, car(colour="red"))


def test_same_input_gives_identical_prediction(pipeline):
    data = car("Audi A4")
    assert predict(pipeline, data) == predict(pipeline, data)


def test_reloaded_model_gives_identical_prediction(pipeline):
    data = car("Skoda Octavia")
    assert predict(joblib.load(MODEL_PATH), data) == predict(pipeline, data)


def test_single_prediction_latency(pipeline):
    predict(pipeline, car())
    timings = []
    for i in range(100):
        data = car(mileage=10_000 + i * 1_000)
        start = time.perf_counter()
        predict(pipeline, data)
        timings.append((time.perf_counter() - start) * 1000)
    median, p95 = statistics.median(timings), float(np.percentile(timings, 95))
    print(f"LATENCY  100 single predictions: median {median:.1f} ms, p95 {p95:.1f} ms, max {max(timings):.1f} ms")
    assert p95 < LATENCY_BUDGET_MS
