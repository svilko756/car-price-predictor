"""Tests for src/cleaning.py: each rule on tiny hand-made frames, plus the real file."""

import numpy as np
import pandas as pd
import pytest

from src import cleaning as c
from src.config import RAW_DATA_PATH, REFERENCE_YEAR

BASE_ROW = {
    "mileage": 80_000,
    "make": "Volkswagen",
    "model": "Golf",
    "fuel": "Gasoline",
    "gear": "Manual",
    "price": 12_000,
    "currency": "EUR",
    "hp": 110.0,
    "year": 2016,
}


def make_df(*overrides: dict) -> pd.DataFrame:
    return pd.DataFrame([{**BASE_ROW, **o} for o in overrides])[c.EXPECTED_COLUMNS]


def test_whitespace_is_trimmed_and_collapsed():
    out = c.standardize_text(make_df({"make": "  Volkswagen ", "model": "Golf   Plus"}))
    assert out.loc[0, "make"] == "Volkswagen"
    assert out.loc[0, "model"] == "Golf Plus"


def test_case_variants_map_to_most_frequent_spelling():
    df = make_df(*[{"model": "Punto Evo"}] * 3, {"model": "Punto EVO"})
    out = c.standardize_text(df)
    assert set(out["model"]) == {"Punto Evo"}


def test_brand_casing_is_not_mangled():
    out = c.standardize_text(make_df({"make": "BMW"}, {"make": "smart"}, {"make": "MINI"}))
    assert list(out["make"]) == ["BMW", "smart", "MINI"]


def test_rare_fuels_are_grouped_and_common_ones_kept():
    df = make_df(
        {"fuel": "CNG"},
        {"fuel": "Hydrogen"},
        {"fuel": "Plug-in Hybrid"},
        {"fuel": "LPG"},
        {"fuel": "Diesel"},
        {"fuel": np.nan},
    )
    out = c.standardize_text(df)
    assert list(out["fuel"][:5]) == ["Other", "Other", "Plug-in Hybrid", "LPG", "Diesel"]
    assert pd.isna(out.loc[5, "fuel"])


def test_make_spellings_are_standardised():
    out = c.standardize_text(make_df({"make": "VW"}, {"make": "Gmc"}, {"make": "Audi"}))
    assert list(out["make"]) == ["Volkswagen", "GMC", "Audi"]


@pytest.mark.parametrize(
    "price,currency,expected",
    [(12_000, "EUR", 12_000), (19_558, "BGN", 10_000), (5_000, "USD", np.nan), (5_000, np.nan, np.nan)],
)
def test_prices_are_converted_to_eur_at_the_fixed_rate(price, currency, expected):
    out = c.convert_price_to_eur(c.enforce_dtypes(c.standardize_text(
        make_df({"price": price, "currency": currency}))))
    if np.isnan(expected):
        assert pd.isna(out.loc[0, "price"])
    else:
        assert out.loc[0, "price"] == expected and out.loc[0, "currency"] == "EUR"


def test_load_raw_reads_the_scraper_format(tmp_path):
    raw = make_df({}).rename(columns={"mileage": "mileage_km"}).assign(url="https://x", title="VW Golf")
    raw.to_csv(tmp_path / "raw.csv", index=False)
    df = c.load_raw(tmp_path / "raw.csv")
    assert list(df.columns) == c.EXPECTED_COLUMNS


def test_semi_automatic_maps_to_automatic():
    out = c.standardize_text(make_df({"gear": "Semi-automatic"}))
    assert out.loc[0, "gear"] == "Automatic"


def test_missing_model_becomes_unknown_but_gear_stays_nan():
    out = c.standardize_text(make_df({"model": np.nan, "gear": np.nan}))
    assert out.loc[0, "model"] == c.UNKNOWN_MODEL
    assert pd.isna(out.loc[0, "gear"])


def test_exact_duplicates_keep_first_occurrence():
    df = make_df({}, {}, {"price": 13_000})
    assert c.is_duplicate(df).tolist() == [False, True, False]


def test_duplicates_are_detected_after_standardisation():
    df, _ = c.clean(make_df({"make": "Volkswagen"}, {"make": " Volkswagen  "}))
    assert len(df) == 1


@pytest.mark.parametrize(
    "override",
    [
        {"make": "Други"},
        {"make": "Microcar", "model": "M.Go", "hp": 8.0},
        {"make": "Renault", "model": "Twizy", "hp": 17.0},
    ],
)
def test_out_of_scope_rows_are_flagged(override):
    assert c.is_out_of_scope(make_df(override)).iloc[0]


def test_regular_renault_is_in_scope():
    assert not c.is_out_of_scope(make_df({"make": "Renault", "model": "Clio"})).iloc[0]


@pytest.mark.parametrize(
    "price,dropped",
    [(c.MIN_PRICE - 1, True), (c.MIN_PRICE, False), (c.MAX_PRICE, False), (c.MAX_PRICE + 1, True),
     (np.nan, True)],
)
def test_price_bounds_are_inclusive(price, dropped):
    assert c.is_invalid_price(make_df({"price": price})).iloc[0] == dropped


def test_year_range_is_2000_to_2026_inclusive():
    assert (c.MIN_YEAR, c.MAX_YEAR, REFERENCE_YEAR) == (2000, 2026, 2026)
    df = make_df({"year": 2026}, {"year": 2027}, {"year": 2000}, {"year": 1999})
    assert c.is_invalid_year(df).tolist() == [False, True, False, True]


def test_mileage_bounds():
    df = make_df({"mileage": 0}, {"mileage": c.MAX_MILEAGE}, {"mileage": 999_999}, {"mileage": -5})
    assert c.is_invalid_mileage(df).tolist() == [False, False, True, True]


def test_km_per_year_rule_floors_age_at_one():
    df = make_df(
        {"year": REFERENCE_YEAR, "mileage": 59_000},
        {"year": REFERENCE_YEAR, "mileage": 70_000},
        {"year": REFERENCE_YEAR - 5, "mileage": 250_000},
    )
    assert c.is_implausible_km_per_year(df).tolist() == [False, True, False]


def test_low_mileage_rule_only_hits_older_cars():
    df = make_df(
        {"year": REFERENCE_YEAR - 5, "mileage": 50},
        {"year": REFERENCE_YEAR - 1, "mileage": 50},
        {"year": REFERENCE_YEAR - 5, "mileage": 1_000},
    )
    assert c.is_used_with_implausibly_low_mileage(df).tolist() == [True, False, False]


def test_implausible_hp_is_nulled_not_dropped():
    df = make_df({"hp": 1.0}, {"hp": 110.0}, {"hp": np.nan}, {"hp": 5_000.0})
    out = c.null_implausible_hp(df)
    assert len(out) == 4
    assert out["hp"].isna().tolist() == [True, False, True, True]


def test_missing_hp_is_not_imputed():
    df, _ = c.clean(make_df({"hp": np.nan}, {"hp": 150.0, "price": 20_000}))
    assert df["hp"].isna().sum() == 1


def test_report_counts_add_up():
    df = make_df({}, {}, {"price": 50}, {"mileage": 9_999_999}, {"make": "Други"})
    out, report = c.clean(df)
    assert report.rows_before == 5
    assert report.rows_after == len(out) == 1
    assert sum(r.rows_dropped for r in report.drop_rules) == 4


def test_clean_output_has_eur_prices_and_no_currency_column():
    out, _ = c.clean(make_df({}, {"price": 19_558, "currency": "BGN", "model": "Polo"}))
    assert list(out.columns) == c.OUTPUT_COLUMNS
    assert out["price"].tolist() == [12_000, 10_000]


def test_clean_is_idempotent():
    once, _ = c.clean(make_df({}, {}, {"price": 50}, {"hp": 2.0, "price": 9_000}))
    twice, report = c.clean(once.assign(currency="EUR"))
    pd.testing.assert_frame_equal(once, twice)
    assert all(r.rows_dropped == 0 for r in report.drop_rules)


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="raw dataset not present")
def test_real_dataset_invariants():
    df, report = c.clean(c.load_raw())
    assert 0.9 * report.rows_before < len(df) < report.rows_before
    assert not df.duplicated().any()
    assert df["price"].between(c.MIN_PRICE, c.MAX_PRICE).all()
    assert df["year"].between(c.MIN_YEAR, c.MAX_YEAR).all()
    assert df["mileage"].between(0, c.MAX_MILEAGE).all()
    assert df["hp"].dropna().between(c.MIN_PLAUSIBLE_HP, c.MAX_PLAUSIBLE_HP).all()
    assert df["model"].notna().all()
    assert not df["make"].isin(c.NON_CAR_MAKES | c.QUADRICYCLE_MAKES).any()
    assert not df["make"].isin(c.MAKE_MAP.keys()).any()
    assert set(df["fuel"].dropna()) <= {
        "Gasoline", "Diesel", "Hybrid", "Plug-in Hybrid", "Electric", "LPG", "Other"
    }
