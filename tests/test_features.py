"""Tests for src/features.py: row-level features, GroupImputer and the preprocessor."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split

from src import features as f
from src.config import PROCESSED_DATA_PATH, RANDOM_STATE, REFERENCE_YEAR

BASE_ROW = {
    "mileage": 80_000,
    "make": "Volkswagen",
    "model": "Golf",
    "fuel": "Gasoline",
    "gear": "Manual",
    "offerType": "Used",
    "price": 12_000,
    "hp": 110.0,
    "year": 2016,
}


def make_df(*overrides: dict) -> pd.DataFrame:
    return pd.DataFrame([{**BASE_ROW, **o} for o in overrides])


# ======================================================================== row features
def test_car_age_uses_reference_year_and_never_goes_negative():
    years = pd.Series([REFERENCE_YEAR, REFERENCE_YEAR - 10, REFERENCE_YEAR + 1])
    assert f.car_age(years).tolist() == [0, 10, 0]


def test_km_per_year_with_age_zero_does_not_divide_by_zero():
    out = f.add_features(make_df({"year": REFERENCE_YEAR, "mileage": 15_000}))
    assert out.loc[0, "car_age"] == 0
    assert out.loc[0, "km_per_year"] == 15_000  # age floored at 1
    assert np.isfinite(out["km_per_year"]).all()


def test_km_per_year_regular_case():
    out = f.add_features(make_df({"year": REFERENCE_YEAR - 5, "mileage": 100_000}))
    assert out.loc[0, "km_per_year"] == 20_000


def test_zero_mileage_gives_zero_log_mileage():
    out = f.add_features(make_df({"mileage": 0}))
    assert out.loc[0, "log_mileage"] == 0.0


def test_missing_hp_propagates_as_nan_without_error():
    out = f.add_features(make_df({"hp": np.nan}, {"hp": 150.0}))
    assert pd.isna(out.loc[0, "log_hp"])
    assert out.loc[1, "log_hp"] == pytest.approx(np.log(150))


@pytest.mark.parametrize(
    "make,tier",
    [
        ("Dacia", "budget"),
        ("Volkswagen", "mainstream"),
        ("BMW", "premium"),
        ("Land", "premium"),  # dataset spelling of Land Rover
        ("Porsche", "luxury"),
        ("Aston", "luxury"),  # dataset spelling of Aston Martin
        ("SomeNewBrand", f.DEFAULT_TIER),
    ],
)
def test_brand_tier_mapping(make, tier):
    assert f.brand_tier(pd.Series([make])).iloc[0] == tier


def test_no_make_is_listed_in_two_tiers():
    seen = [m for makes in f.BRAND_TIERS.values() for m in makes]
    assert len(seen) == len(set(seen))


def test_is_electrified_keeps_unknown_fuel_as_nan():
    fuels = pd.Series(["Electric", "Hybrid-Petrol", "Diesel", np.nan], dtype="str")
    out = f.is_electrified(fuels)
    assert out.iloc[:3].tolist() == [1.0, 1.0, 0.0]
    assert pd.isna(out.iloc[3])


def test_is_nearly_new():
    df = make_df({"offerType": "Used"}, {"offerType": "Pre-registered"},
                 {"offerType": "Demonstration"}, {"offerType": "Employee's car"})
    assert f.add_features(df)["is_nearly_new"].tolist() == [0, 1, 1, 1]


def test_make_model_disambiguates_shared_model_names():
    out = f.add_features(make_df({"make": "BMW", "model": "Unknown"},
                                 {"make": "Audi", "model": "Unknown"}))
    assert out["make_model"].nunique() == 2


def test_add_features_does_not_mutate_input_and_keeps_rows():
    df = make_df({}, {"year": 2020})
    snapshot = df.copy()
    out = f.add_features(df)
    pd.testing.assert_frame_equal(df, snapshot)
    assert len(out) == len(df)
    assert set(f.NEW_FEATURES) <= set(out.columns)


def test_row_features_do_not_depend_on_other_rows():
    """The leakage-free guarantee: a row's features are the same alone or in a batch."""
    batch = make_df({}, {"year": 2012, "mileage": 200_000, "make": "Porsche"}, {"hp": np.nan})
    together = f.add_features(batch)
    for i in range(len(batch)):
        alone = f.add_features(batch.iloc[[i]])
        pd.testing.assert_frame_equal(alone, together.iloc[[i]])


# ======================================================================== GroupImputer
@pytest.fixture
def train_df():
    return make_df(
        {"make": "VW", "model": "Golf", "hp": 100.0, "gear": "Manual"},
        {"make": "VW", "model": "Golf", "hp": 120.0, "gear": "Manual"},
        {"make": "VW", "model": "Golf", "hp": 300.0, "gear": "Automatic"},
        {"make": "VW", "model": "Polo", "hp": 70.0, "gear": "Manual"},
        {"make": "BMW", "model": "320", "hp": 180.0, "gear": "Automatic"},
        {"make": "BMW", "model": "320", "hp": 190.0, "gear": "Automatic"},
    )


def test_imputer_uses_make_model_median_first(train_df):
    imp = f.GroupImputer(columns=["hp"]).fit(train_df)
    out = imp.transform(make_df({"make": "VW", "model": "Golf", "hp": np.nan}))
    assert out.loc[0, "hp"] == 120.0  # median of 100, 120, 300


def test_imputer_falls_back_to_make_then_global(train_df):
    imp = f.GroupImputer(columns=["hp"]).fit(train_df)
    test = make_df(
        {"make": "VW", "model": "Passat", "hp": np.nan},  # unseen model -> VW median
        {"make": "Tesla", "model": "Model 3", "hp": np.nan},  # unseen make -> global
    )
    out = imp.transform(test)
    assert out.loc[0, "hp"] == 110.0  # median of VW: 70, 100, 120, 300
    assert out.loc[1, "hp"] == 150.0  # global median of all six


def test_imputer_categorical_mode(train_df):
    imp = f.GroupImputer(columns=["gear"]).fit(train_df)
    out = imp.transform(make_df({"make": "VW", "model": "Golf", "gear": np.nan},
                                {"make": "BMW", "model": "X5", "gear": np.nan}))
    assert out["gear"].tolist() == ["Manual", "Automatic"]


def test_imputer_mode_ties_are_broken_alphabetically():
    train = make_df({"gear": "Manual"}, {"gear": "Automatic"})
    out = f.GroupImputer(columns=["gear"]).fit(train).transform(make_df({"gear": np.nan}))
    assert out.loc[0, "gear"] == "Automatic"


def test_imputer_min_group_size_skips_tiny_groups(train_df):
    imp = f.GroupImputer(columns=["hp"], min_group_size=2).fit(train_df)
    out = imp.transform(make_df({"make": "VW", "model": "Polo", "hp": np.nan}))
    assert out.loc[0, "hp"] == 110.0  # Polo has 1 row -> falls back to VW median


def test_imputer_never_touches_observed_values(train_df):
    imp = f.GroupImputer(columns=["hp"]).fit(train_df)
    pd.testing.assert_frame_equal(imp.transform(train_df), train_df)


def test_imputer_learns_only_from_fit_data(train_df):
    """No leakage: test rows, however extreme, never change the filled values."""
    imp = f.GroupImputer(columns=["hp"]).fit(train_df)
    test = make_df({"make": "VW", "model": "Golf", "hp": np.nan},
                   {"make": "VW", "model": "Golf", "hp": 9_999.0})
    assert imp.transform(test).loc[0, "hp"] == 120.0


def test_imputer_is_sklearn_compatible(train_df):
    imp = f.GroupImputer(columns=["hp"], min_group_size=3)
    assert clone(imp).get_params()["min_group_size"] == 3
    with pytest.raises(NotFittedError):
        imp.transform(train_df)


# ======================================================================== preprocessor
@pytest.fixture
def synthetic():
    rng = np.random.default_rng(RANDOM_STATE)
    n = 80
    df = pd.DataFrame({
        "mileage": rng.integers(0, 200_000, n),
        "make": rng.choice(["Volkswagen", "BMW", "Dacia"], n),
        "model": rng.choice(["A", "B"], n),
        "fuel": rng.choice(["Gasoline", "Diesel", "Electric"], n),
        "gear": rng.choice(["Manual", "Automatic"], n),
        "offerType": rng.choice(["Used", "Pre-registered"], n),
        "hp": rng.uniform(60, 300, n),
        "year": rng.integers(2011, 2022, n),
    })
    df.loc[::7, "hp"] = np.nan
    df.loc[::11, "gear"] = np.nan
    df.loc[::13, "fuel"] = np.nan
    y = np.log(rng.uniform(3_000, 60_000, n))
    return df, y


@pytest.mark.parametrize("kind", ["tree", "linear"])
def test_preprocessor_outputs_complete_numeric_matrix(synthetic, kind):
    X, y = synthetic
    Xt = f.build_preprocessor(kind).fit_transform(X, y)
    assert len(Xt) == len(X)
    assert not Xt.isna().any().any()
    assert all(pd.api.types.is_numeric_dtype(t) for t in Xt.dtypes)
    assert {"car_age", "make", "make_model", "is_electrified"} <= set(Xt.columns)
    expected_numeric = f.NUMERIC_FEATURES_TREE if kind == "tree" else f.NUMERIC_FEATURES_LINEAR
    assert set(expected_numeric) <= set(Xt.columns)


def test_tree_features_exclude_km_per_year():
    """km_per_year mixes age and mileage, so it would break the monotonic guarantee."""
    assert "km_per_year" not in f.NUMERIC_FEATURES_TREE
    assert "km_per_year" in f.NUMERIC_FEATURES_LINEAR


def test_preprocessor_handles_unseen_categories(synthetic):
    X, y = synthetic
    pre = f.build_preprocessor("tree").fit(X, y)
    new = X.iloc[[0]].assign(make="Tesla", model="Model 3", fuel="Hydrogen", hp=np.nan)
    out = pre.transform(new)
    assert not out.isna().any().any()


def test_preprocessor_rejects_unknown_kind():
    with pytest.raises(ValueError):
        f.build_preprocessor("forest")


@pytest.mark.skipif(not PROCESSED_DATA_PATH.exists(), reason="run `python -m src.cleaning` first")
def test_preprocessor_on_real_split():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    assert set(df["make"]) <= set(f.MAKE_TO_TIER), "every make should have an explicit tier"
    X, y = df.drop(columns=f.TARGET), np.log(df[f.TARGET])
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    pre = f.build_preprocessor("tree").fit(X_train, y_train)
    out = pre.transform(X_test)
    assert len(out) == len(X_test)
    assert not out.isna().any().any()
